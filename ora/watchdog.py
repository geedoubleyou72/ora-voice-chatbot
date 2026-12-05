"""Resource watchdog (amendment A2).

Measures instead of guessing. Every WATCHDOG_INTERVAL_S it samples:
  - server process: RSS, OS handles, threads
  - TTS worker process: RSS, OS handles, threads, VRAM (nvidia-smi, once a sample)
  - GPU free VRAM (torch.cuda.mem_get_info, from Health)
and appends a row to logs/metrics/resources.jsonl.

It acts only on evidence:
  - LEAK   a metric keeps climbing: least-squares slope over the last
           WATCHDOG_TREND_SAMPLES samples above its per-minute threshold AND the
           total rise over that window above its floor AND most steps upward.
  - CEILING the worker crosses a hard limit (RSS / VRAM), or the GPU is nearly full.

Worker leak/ceiling -> recycle the TTS worker, but only BETWEEN turns (no turn
running and nothing said for WATCHDOG_IDLE_S), at most once per
WATCHDOG_MIN_RECYCLE_GAP_S, and it gives up after WATCHDOG_MAX_RECYCLES_PER_HOUR.
Server leak -> warn (a process can't recycle itself mid-session).

Boot: a pidfile (logs/cache/tts_worker.pid, pid + create_time) identifies a
worker left behind by a crashed previous run; it is killed before the new one
spawns. pid reuse is ruled out by matching create_time.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
from collections import deque
from typing import Optional

from . import config, log as logmod

log = logging.getLogger("ora.watchdog")

MB = 1024 * 1024

# metric -> (slope threshold per minute, minimum total rise over the window, label, unit divisor, unit)
TRENDS = {
    "worker_rss":     (15 * MB, 300 * MB, "voice engine memory", MB, "MB"),
    "worker_vram":    (15 * MB, 300 * MB, "voice engine VRAM", MB, "MB"),
    "worker_handles": (4, 150, "voice engine handles", 1, ""),
    "server_rss":     (15 * MB, 300 * MB, "ORA server memory", MB, "MB"),
    "server_handles": (4, 150, "ORA server handles", 1, ""),
    "server_threads": (0.5, 20, "ORA server threads", 1, ""),
}
WORKER_KEYS = {"worker_rss", "worker_vram", "worker_handles"}


# ---------------------------------------------------------------- pure logic (tested)
def slope_per_min(points: list[tuple[float, float]]) -> float:
    """Least-squares slope of (t_seconds, value) in value-per-minute. 0 if degenerate."""
    n = len(points)
    if n < 2:
        return 0.0
    mt = sum(p[0] for p in points) / n
    mv = sum(p[1] for p in points) / n
    num = sum((t - mt) * (v - mv) for t, v in points)
    den = sum((t - mt) ** 2 for t, _ in points)
    return 0.0 if den == 0 else num / den * 60.0


def detect_leaks(samples: list[dict], window: int) -> list[dict]:
    """Return one finding per metric that is climbing steadily over the last `window` samples."""
    if len(samples) < window:
        return []
    recent = samples[-window:]
    out = []
    for key, (slope_min, rise_min, label, div, unit) in TRENDS.items():
        pts = [(s["ts"], s[key]) for s in recent if s.get(key) is not None]
        if len(pts) < window:
            continue
        # a worker restart inside the window resets its numbers — not a leak
        if key in WORKER_KEYS and len({s.get("worker_pid") for s in recent}) > 1:
            continue
        rise = pts[-1][1] - pts[0][1]
        ups = sum(1 for a, b in zip(pts, pts[1:]) if b[1] > a[1])
        sl = slope_per_min(pts)
        if sl >= slope_min and rise >= rise_min and ups >= 0.6 * (len(pts) - 1):
            out.append({"kind": "leak", "key": key, "label": label,
                        "slope": round(sl / div, 1), "rise": round(rise / div, 1), "unit": unit,
                        "minutes": round((pts[-1][0] - pts[0][0]) / 60.0, 1)})
    return out


def ceilings_for(base: Optional[dict] = None) -> tuple[float, float]:
    """Voice-engine RAM / VRAM ceilings in GB. A set value wins; 0 = automatic:
    headroom x what this worker used right after it loaded, never under the
    defaults — classic Chatterbox idles at ~8.4 GB private bytes, so the old
    fixed 6 GB recycled it on every launch (A10.5 real run, 2026-10-09)."""
    fixed = float(getattr(config, "WATCHDOG_WORKER_CEILING_GB", 0) or 0)
    if fixed > 0:
        return fixed, max(fixed, config.WATCHDOG_WORKER_VRAM_GB)
    k = float(getattr(config, "WATCHDOG_AUTO_HEADROOM", 1.5))
    b = base or {}
    rss = config.WATCHDOG_WORKER_RSS_GB
    vram = config.WATCHDOG_WORKER_VRAM_GB
    if b.get("rss"):
        rss = max(rss, round(b["rss"] / 1024 / MB * k, 1))
    if b.get("vram"):
        vram = max(vram, round(b["vram"] / 1024 / MB * k, 1))
    return rss, vram


def detect_ceilings(s: dict, limits: Optional[tuple[float, float]] = None) -> list[dict]:
    out = []
    rss_gb, vram_gb = limits or ceilings_for()
    if s.get("worker_rss") is not None and s["worker_rss"] > rss_gb * 1024 * MB:
        out.append({"kind": "ceiling", "key": "worker_rss", "label": "voice engine memory",
                    "value": round(s["worker_rss"] / 1024 / MB, 2), "limit": rss_gb, "unit": "GB"})
    if s.get("worker_vram") is not None and s["worker_vram"] > vram_gb * 1024 * MB:
        out.append({"kind": "ceiling", "key": "worker_vram", "label": "voice engine VRAM",
                    "value": round(s["worker_vram"] / 1024 / MB, 2), "limit": vram_gb, "unit": "GB"})
    if s.get("gpu_free_gb") is not None and s["gpu_free_gb"] < config.WATCHDOG_GPU_FREE_MIN_GB:
        out.append({"kind": "ceiling", "key": "gpu_free_gb", "label": "free GPU memory",
                    "value": s["gpu_free_gb"], "limit": config.WATCHDOG_GPU_FREE_MIN_GB, "unit": "GB"})
    return out


def describe(f: dict) -> str:
    if f["kind"] == "leak":
        u = f" {f['unit']}" if f["unit"] else ""
        return f"{f['label']} climbed {f['rise']:g}{u} in {f['minutes']:g} min ({f['slope']:g}{u}/min)"
    below = f["key"] == "gpu_free_gb"
    return f"{f['label']} {f['value']:g} {f['unit']} ({'under' if below else 'over'} the {f['limit']:g} {f['unit']} limit)"


# ---------------------------------------------------------------- process probes
def _proc_stats(pid: Optional[int]) -> dict:
    if not pid:
        return {}
    try:
        import psutil
        p = psutil.Process(pid)
        with p.oneshot():
            mi = p.memory_info()
            # O4 #5: private bytes (commit), not the working set — Windows trims the working
            # set under GPU/RAM pressure (image gen took the server to 42 MB) and the refill
            # looked like a 900 MB leak. Private bytes only grow when the process allocates.
            rss = getattr(mi, "private", None) or mi.rss
            handles = p.num_handles() if hasattr(p, "num_handles") else p.num_fds()
            threads = p.num_threads()
        return {"rss": rss, "handles": handles, "threads": threads}
    except Exception:
        return {}


_NVSMI_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _vram_by_pid() -> dict[int, int]:
    """{pid: bytes} from nvidia-smi. Empty if unavailable (Windows WDDM often hides per-process use)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=4, creationflags=_NVSMI_FLAGS)
        out = {}
        for line in r.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                out[int(parts[0])] = int(parts[1]) * MB
        return out
    except Exception:
        return {}


# ---------------------------------------------------------------- orphan reaper
def pidfile_path():
    return config.ROOT / "logs" / "cache" / "tts_worker.pid"


def record_worker(pid: Optional[int]) -> None:
    try:
        import psutil
        ct = psutil.Process(pid).create_time() if pid else 0
        pidfile_path().parent.mkdir(parents=True, exist_ok=True)
        pidfile_path().write_text(json.dumps({"pid": pid, "create_time": ct, "server_pid": os.getpid()}), encoding="utf-8")
    except Exception as exc:
        log.debug("pidfile write: %s", exc)


def reap_orphans() -> list[int]:
    """Kill a TTS worker left by a previous ORA run. Returns the pids killed."""
    killed = []
    path = pidfile_path()
    if not path.exists():
        return killed
    try:
        import psutil
        rec = json.loads(path.read_text(encoding="utf-8"))
        pid, ct = rec.get("pid"), rec.get("create_time")
        if pid and pid != os.getpid() and psutil.pid_exists(pid):
            p = psutil.Process(pid)
            if ct and abs(p.create_time() - ct) < 1.0:          # same process, not a reused pid
                log.warning("watchdog: found voice engine pid %d left by a previous run (server pid %s) — killing it",
                            pid, rec.get("server_pid"))
                p.kill()
                try:
                    p.wait(timeout=5)
                except Exception:
                    pass
                killed.append(pid)
    except Exception as exc:
        log.debug("orphan reap: %s", exc)
    try:
        path.unlink()
    except Exception:
        pass
    return killed


# ---------------------------------------------------------------- the watchdog
class Watchdog:
    def __init__(self, engines):
        self.e = engines
        self.samples: deque = deque(maxlen=max(60, config.WATCHDOG_TREND_SAMPLES * 3))
        self.findings: list[dict] = []
        self.pending: list[dict] = []         # worker findings waiting for an idle moment
        self.recycles: deque = deque(maxlen=20)
        self.last_action: dict = {}
        self.reaped: list[int] = []
        self.seq = 0
        self.gave_up = False
        self.server_warned_at = 0.0
        self._task: Optional[asyncio.Task] = None
        self._last_worker_pid: Optional[int] = None
        self.base: dict = {}                  # A10.5: this worker's memory right after it loaded
        self._last_info_log = 0.0
        self._was_quiet = ""

    # ---- sampling
    def sample(self) -> dict:
        me = _proc_stats(os.getpid())
        wpid = self.e.tts.proc.pid if (self.e.tts and self.e.tts.alive()) else None
        wk = _proc_stats(wpid)
        vram = _vram_by_pid() if wpid else {}
        gpu = (self.e.health.gpu if self.e.health else {}) or {}
        return {
            "ts": time.time(),
            "server_rss": me.get("rss"), "server_handles": me.get("handles"), "server_threads": me.get("threads"),
            "worker_pid": wpid, "worker_rss": wk.get("rss"), "worker_handles": wk.get("handles"),
            "worker_threads": wk.get("threads"), "worker_vram": vram.get(wpid) if wpid else None,
            "gpu_free_gb": gpu.get("free_gb"),
        }

    def _row(self, s: dict) -> dict:
        mb = lambda v: None if v is None else round(v / MB)
        return {"server_rss_mb": mb(s["server_rss"]), "server_handles": s["server_handles"],
                "server_threads": s["server_threads"], "worker_pid": s["worker_pid"],
                "worker_rss_mb": mb(s["worker_rss"]), "worker_handles": s["worker_handles"],
                "worker_threads": s["worker_threads"], "worker_vram_mb": mb(s["worker_vram"]),
                "gpu_free_gb": s["gpu_free_gb"]}

    async def tick(self) -> None:
        loop = asyncio.get_running_loop()
        s = await loop.run_in_executor(None, self.sample)
        if s["worker_pid"] and s["worker_pid"] != self._last_worker_pid:
            self._last_worker_pid = s["worker_pid"]
            await loop.run_in_executor(None, record_worker, s["worker_pid"])
            self.base = {"pid": s["worker_pid"], "rss": s.get("worker_rss"), "vram": s.get("worker_vram")}
            rss_gb, vram_gb = ceilings_for(self.base)
            mb = lambda v: "?" if v is None else round(v / MB)  # noqa: E731
            log.info("watchdog: voice engine (%s) baseline %s MB RAM / %s MB VRAM → ceilings %.1f / %.1f GB (%s)",
                     getattr(config, "TTS_ENGINE", "?"), mb(s.get("worker_rss")), mb(s.get("worker_vram")), rss_gb, vram_gb,
                     "set" if getattr(config, "WATCHDOG_WORKER_CEILING_GB", 0) else "automatic")
        self.samples.append(s)
        self.seq += 1
        row = self._row(s)
        logmod.jsonl("resources", row)
        if time.time() - self._last_info_log >= 600:
            self._last_info_log = time.time()
            log.info("watchdog: server %s MB / %s handles / %s threads · voice %s MB / %s handles / VRAM %s MB · GPU free %s GB",
                     row["server_rss_mb"], row["server_handles"], row["server_threads"], row["worker_rss_mb"],
                     row["worker_handles"], row["worker_vram_mb"], row["gpu_free_gb"])
        quiet = self.quiet_reason()
        if quiet:
            # A11: the parked voice (CPU RAM) and the big model (full GPU) are expected — no ceilings,
            # no recycle (a fresh worker would load onto the GPU the work model is using).
            # O4 #5: same while the studio paints (park/unpark swings both processes' memory).
            self.findings, self.pending = [], []
            self._was_quiet = quiet
            return
        if self._was_quiet:
            # memory moved for a known reason — don't read the refill as a trend
            log.info("watchdog: %s over — trend window restarted", self._was_quiet)
            self._was_quiet = ""
            self.samples.clear()
            self.samples.append(s)
        found = detect_leaks(list(self.samples), config.WATCHDOG_TREND_SAMPLES) + detect_ceilings(s, ceilings_for(self.base))
        new = [f for f in found if (f["kind"], f["key"]) not in {(x["kind"], x["key"]) for x in self.findings}]
        self.findings = found
        for f in new:
            log.warning("watchdog: %s", describe(f))
        worker = [f for f in found if f["key"] in WORKER_KEYS]
        # a nearly-full GPU is only the voice engine's fault if its own VRAM is climbing
        if worker and config.WATCHDOG_AUTO_RECYCLE:
            self.pending = worker
        server = [f for f in found if f["key"].startswith("server_")]
        if server and time.time() - self.server_warned_at > 1800:
            self.server_warned_at = time.time()
            await self._notice("ORA's own memory is climbing (" + describe(server[0]) +
                               "). Restart ORA when it suits you — it's logged in resources.jsonl.", "warn")
        if any(f["key"] == "gpu_free_gb" for f in new) and not worker:
            await self._notice("GPU memory is nearly full and ORA's voice isn't the one growing — "
                               "check the brain's model size (Advisor) or other GPU apps.", "warn")

    def quiet_reason(self) -> str:
        """Work mode or a painting in progress: big, expected memory moves — not leaks."""
        work = getattr(self.e, "work", None)
        if work is not None and (getattr(work, "active", False) or getattr(work, "busy", False)):
            return "work mode"
        studio = getattr(self.e, "studio", None)
        try:
            if studio is not None and studio.busy():
                return "painting"
        except Exception:
            pass
        return ""

    # ---- recycling
    def idle(self) -> bool:
        now = time.time()
        for s in list(self.e.sessions.values()):
            if s.turn is not None or now - s.last_activity < config.WATCHDOG_IDLE_S:
                return False
        return True

    def can_recycle(self) -> tuple[bool, str]:
        now = time.time()
        if self.gave_up:
            return False, "gave up"
        if self.recycles and now - self.recycles[-1] < config.WATCHDOG_MIN_RECYCLE_GAP_S:
            return False, "cooldown"
        if sum(1 for t in self.recycles if now - t < 3600) >= config.WATCHDOG_MAX_RECYCLES_PER_HOUR:
            self.gave_up = True
            return False, "limit"
        return True, ""

    async def recycle(self, reason: str, *, manual: bool = False) -> bool:
        if not manual:
            ok, why = self.can_recycle()
            if not ok:
                if why == "limit":
                    log.error("watchdog: voice engine recycled %d times in an hour — stopping auto-recycle",
                              config.WATCHDOG_MAX_RECYCLES_PER_HOUR)
                    await self._notice("The voice engine keeps growing even after refreshes. Auto-refresh is off "
                                       "until ORA restarts — the numbers are in logs/metrics/resources.jsonl.", "error")
                return False
        if self.e.restart_lock.locked():
            return False
        self.recycles.append(time.time())
        self.pending = []
        before = self.samples[-1] if self.samples else {}
        log.warning("watchdog: recycling the voice engine (%s)", reason)
        await self._notice(f"Refreshing the voice engine — {reason}. Back in about half a minute.", "info")
        async with self.e.restart_lock:
            await self.e.restart_tts()
        self.last_action = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason, "manual": manual,
                            "before_rss_mb": None if before.get("worker_rss") is None else round(before["worker_rss"] / MB)}
        self.samples.clear()          # new worker: trends restart from zero
        self.findings = []
        return True

    async def _notice(self, text: str, level: str) -> None:
        for s in list(self.e.sessions.values()):
            try:
                await s.notice(text, level)
            except Exception:
                pass

    # ---- loop
    async def _loop(self) -> None:
        next_sample = 0.0
        while True:
            try:
                now = time.time()
                if now >= next_sample:
                    next_sample = now + config.WATCHDOG_INTERVAL_S
                    await self.tick()
                if self.pending and self.idle():
                    await self.recycle("; ".join(describe(f) for f in self.pending))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("watchdog loop: %s", exc)
            await asyncio.sleep(2)

    def start(self) -> None:
        if config.WATCHDOG_ENABLED and self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop(), name="ora-watchdog")
            log.info("watchdog: sampling every %ds, leak window %d samples, auto-refresh %s",
                     config.WATCHDOG_INTERVAL_S, config.WATCHDOG_TREND_SAMPLES,
                     "on" if config.WATCHDOG_AUTO_RECYCLE else "off")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        try:
            pidfile_path().unlink()        # clean exit: nothing to reap next boot
        except Exception:
            pass

    # ---- UI
    def payload(self) -> dict:
        rows = [self._row(s) | {"ts": round(s["ts"])} for s in list(self.samples)[-30:]]
        pend = bool(self.pending)
        status = ("off" if not config.WATCHDOG_ENABLED else "gave-up" if self.gave_up
                  else "waiting" if pend else "attention" if self.findings else "ok")
        return {"seq": self.seq, "status": status, "enabled": config.WATCHDOG_ENABLED,
                "auto": config.WATCHDOG_AUTO_RECYCLE, "interval_s": config.WATCHDOG_INTERVAL_S,
                "window": config.WATCHDOG_TREND_SAMPLES, "samples": rows,
                "findings": [dict(f, text=describe(f)) for f in self.findings],
                "last_action": self.last_action, "reaped": self.reaped,
                "recycles_last_hour": sum(1 for t in self.recycles if time.time() - t < 3600)}
