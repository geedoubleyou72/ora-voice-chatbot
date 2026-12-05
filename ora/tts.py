"""
Parent-side proxy for the TTS worker process.

Owns the child process, a reader thread that turns pipe events into calls on
the asyncio loop, and the few commands the session needs: say / cancel /
set_voice / warm / restart.
"""
from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import threading
import time
from typing import Callable, Optional

from . import config
from . import tts_worker

log = logging.getLogger("ora.tts")

EventHandler = Callable[[tuple], None]


class TtsProxy:
    def __init__(self, loop: asyncio.AbstractEventLoop, on_event: EventHandler):
        self.loop = loop
        self.on_event = on_event
        self.proc: Optional[mp.Process] = None
        self.cmd = None
        self.shutting_down = False          # A4 O3: set by the server's stop; no crash report / respawn after this
        self.evt_parent = None
        self._reader: Optional[threading.Thread] = None
        self.ready = asyncio.Event()
        self.info: dict = {}
        self.sr = 24000
        self.engine = ""
        self.voice_path: str = ""
        self.voice_ok: Optional[bool] = None
        self.voice_error: str = ""
        self.swapping: str = ""
        self.warmed = asyncio.Event()
        self.greeting: Optional[tuple] = None       # (key, pcm bytes, audio_s) pre-rendered at warm-up
        self.lines: dict = {}                        # A7: line key → (pcm bytes, audio_s), pre-rendered when idle
        self.want_lines: list = []                   # A15.1: every line ever asked for — re-rendered after a voice change
        self.load_error: str = ""
        self.started_at = 0.0
        self._lock = threading.Lock()
        self.restarts = 0
        self.crashes: list = []
        self.swap_error: Optional[dict] = None   # last failed hot-swap {to, error, at}; cleared by the next set_engine             # D4 step 3: last 3 unexpected exits {at, code} for System › Voice
        self._gpu_gate = None
        self.parked = False
        self._park_wait: Optional[asyncio.Future] = None
        self._park_holders: set = set()             # O4 #20: who needs the voice parked (paint, work)
        self._park_lock: Optional[asyncio.Lock] = None

    # ---- lifecycle ---------------------------------------------------------
    def start(self, hold_gpu: bool = False) -> None:
        """hold_gpu=True (boot only): the worker imports on the CPU and waits for
        release_gpu() before its first CUDA call, so it never cold-starts CUDA at
        the same moment as the server's speech-to-text."""
        self.stop()
        ctx = mp.get_context("spawn")
        gate = ctx.Event()
        if not hold_gpu:
            gate.set()
        self._gpu_gate = gate
        cmd_parent, cmd_child = ctx.Pipe(duplex=False)   # child reads cmds
        evt_parent, evt_child = ctx.Pipe(duplex=False)   # parent reads evts
        init = {
            "engine": config.TTS_ENGINE,
            "device": config.TTS_DEVICE,
            "voice": config.TTS_VOICE_WAV or "",
            "exaggeration": config.TTS_EXAGGERATION,
            "edge_fade_ms": config.TTS_EDGE_FADE_MS,
            "cache_dir": str(config.ROOT / "logs" / "cache"),
            "gpu_gate_s": 6.0,
            "first_lead_ms": config.TTS_FIRST_LEAD_MS,
            "lead_sil_tokens": config.TTS_LEAD_SIL_TOKENS,
            "drop_last_token": bool(getattr(config, "TTS_DROP_LAST_TOKEN", True)),
            "t3_fast": config.TTS_T3_FAST,
            "t3_bf16": config.TTS_T3_BF16,
            "debug_clause0": config.TTS_DEBUG_CLAUSE0,
            "debug_dir": str(config.ROOT / "logs" / "debug" / "clause0"),          # cap on the hold: quiet ears take ~3.6 s, the imports overlap it
        }
        (config.ROOT / "logs" / "cache").mkdir(parents=True, exist_ok=True)
        self.engine = init["engine"]
        self.voice_path = init["voice"]
        self.voice_ok = None
        self.ready = asyncio.Event()
        self.warmed = asyncio.Event()
        self.greeting = None
        self.info = {}
        self.load_error = ""
        self.started_at = time.time()
        self.parked = False                          # a fresh worker loads onto the GPU
        self._park_holders = set()
        self.proc = ctx.Process(target=tts_worker.main, args=(cmd_parent, evt_child, init, gate),
                                name="ora-tts", daemon=True)
        self.proc.start()
        cmd_parent.close()
        evt_child.close()
        self.cmd = cmd_child
        self.evt_parent = evt_parent
        self._reader = threading.Thread(target=self._read_loop, args=(evt_parent, self.proc),
                                        name="ora-tts-reader", daemon=True)
        self._reader.start()
        log.info("TTS: worker started (pid %s, engine %s)", self.proc.pid, self.engine)

    def stop(self) -> None:
        p, self.proc = self.proc, None
        if self.cmd is not None:
            try:
                self.cmd.send(("quit",))
            except Exception:
                pass
            try:
                self.cmd.close()
            except Exception:
                pass
            self.cmd = None
        if p is not None:
            quick = self.shutting_down               # console close gives the whole shutdown ~5 s
            t0 = time.time()
            p.join(timeout=2.0 if quick else 3)
            if p.is_alive():
                log.warning("TTS: worker did not quit in %.1f s — terminating", time.time() - t0)
                p.terminate()
                p.join(timeout=1.0 if quick else 2)
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
        self.evt_parent = None

    def release_gpu(self) -> None:
        g = self._gpu_gate
        if g is not None and not g.is_set():
            g.set()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    async def wait_ready(self, timeout: float = 240.0) -> bool:
        try:
            await asyncio.wait_for(self.ready.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    # ---- commands ----------------------------------------------------------
    def _send(self, msg: tuple) -> bool:
        with self._lock:
            c = self.cmd
            if c is None:
                return False
            try:
                c.send(msg)
                return True
            except Exception as exc:
                log.warning("TTS: send failed: %s", exc)
                return False

    def say(self, turn: int, seq: int, text: str) -> bool:
        return self._send(("say", turn, seq, text, self._params()))

    def cancel(self, turn: int) -> None:
        self._send(("cancel", turn))

    def set_voice(self, path: str, exaggeration: float) -> None:
        self.voice_path = path or ""
        self.voice_ok = None
        self._send(("voice", path or "", float(exaggeration)))
        # No greeting re-render here: a warm render parked in front of the next
        # reply cost 0.4-1.6 s after every voice switch (log 2026-09-23). The
        # greeting key now mismatches, so greet() renders live; next boot re-caches.

    def set_engine(self, kind: str) -> bool:
        """Hot-swap the engine inside the running worker: the new one loads and
        warms on a side thread while the current one keeps talking."""
        self.swapping = kind
        self.swap_error = None
        return self._send(("engine", kind))

    async def park(self, on: bool = True, timeout: float = 60.0, owner: str = "_") -> dict:
        """A8: move the voice models to the CPU (on) or back to the GPU (off).
        Returns {"ok", "ms", "modules"} or {"ok": False, "error"}.
        O4 #20: reference-counted by `owner` and serialized — a paint and work mode
        overlapping used to share one future slot (one waiter hung 60 s) and the first
        to finish unparked the voice onto the GPU the other still needed."""
        if self._park_lock is None:
            self._park_lock = asyncio.Lock()
        async with self._park_lock:
            if on:
                if self.parked and self._park_holders:
                    self._park_holders.add(owner)
                    log.info("TTS: voice already parked (%s) — %s shares it", ", ".join(sorted(self._park_holders - {owner})), owner)
                    return {"ok": True, "ms": 0.0, "modules": 0, "shared": True}
                res = await self._park_cmd(True, timeout)
                if res.get("ok"):
                    self._park_holders.add(owner)
                return res
            self._park_holders.discard(owner)
            if self._park_holders and self.parked:
                log.info("TTS: %s done — voice stays parked for %s", owner, ", ".join(sorted(self._park_holders)))
                return {"ok": True, "ms": 0.0, "modules": 0, "kept": sorted(self._park_holders)}
            return await self._park_cmd(False, timeout)

    async def _park_cmd(self, on: bool, timeout: float) -> dict:
        fut = self.loop.create_future()
        self._park_wait = fut
        if not self._send(("park",) if on else ("unpark",)):
            self._park_wait = None
            return {"ok": False, "error": "voice engine not running"}
        try:
            res = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            res = {"ok": False, "error": f"no answer in {timeout:.0f} s"}
        finally:
            self._park_wait = None
        if res.get("ok"):
            self.parked = on
        return res

    def _park_done(self, res: dict) -> None:
        f = self._park_wait
        if f is not None and not f.done():
            f.set_result(res)

    def _params(self) -> dict:
        return {"temperature": config.TTS_TEMPERATURE,
                "cfg_weight": config.TTS_CFG_WEIGHT,
                "exaggeration": config.TTS_EXAGGERATION}

    def greeting_key(self, text: Optional[str] = None) -> tuple:
        text = config.GREETING_TEXT if text is None else text
        return (text.strip(), config.TTS_VOICE_WAV or "", round(float(config.TTS_EXAGGERATION), 3),
                round(float(config.TTS_TEMPERATURE), 3), config.TTS_ENGINE)

    def warm(self) -> None:
        """Warm the engine by rendering the greeting; the audio is kept for greet()."""
        text = (config.GREETING_TEXT or "").strip()
        self.warmed = asyncio.Event() if self.warmed.is_set() else self.warmed
        self._send(("warm", text, self._params(), self.greeting_key(text) if text else None))

    async def wait_warm(self, timeout: float = 30.0) -> bool:
        try:
            await asyncio.wait_for(self.warmed.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def prerender(self, texts) -> None:
        """Render short fixed lines (A7 fillers) whenever the voice is idle."""
        texts = [t for t in texts if t]
        for t in texts:
            if t not in self.want_lines:
                self.want_lines.append(t)
        self.want_lines = self.want_lines[-24:]
        items = [(t, self.greeting_key(t)) for t in texts if t and self.greeting_key(t) not in self.lines]
        if items:
            self._send(("prerender", items, self._params()))

    def cached_line(self, text: str) -> Optional[tuple]:
        """(pcm, audio_s) when `text` was pre-rendered with the current voice settings."""
        return self.lines.get(self.greeting_key(text))

    def cached_greeting(self) -> Optional[tuple]:
        """(pcm, audio_s) when the pre-rendered greeting matches current settings."""
        g = self.greeting
        if g and g[1] and g[0] == self.greeting_key():
            return g[1], g[2]
        return None

    # ---- reader ------------------------------------------------------------
    def _read_loop(self, conn, proc) -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            except Exception as exc:
                log.warning("TTS: reader error: %s", exc)
                break
            try:
                self._handle(msg)
            except Exception:                        # O4 #19: one bad event must not kill the reader
                log.exception("TTS: event %r failed", msg[0] if isinstance(msg, tuple) and msg else msg)
        # pipe closed: the worker exited
        if self.shutting_down:
            log.info("TTS: worker stopped (shutdown)")
        elif self.proc is proc:      # not a deliberate stop()
            proc.join(timeout=0.5)   # reap it so the exit code is real, not None
            code = proc.exitcode
            log.error("TTS: worker exited unexpectedly (code %s)", code)
            self._post(self.on_event, ("crash", code))

    def _post(self, fn, *args) -> None:
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass

    def _handle(self, msg: tuple) -> None:
        op = msg[0]
        if op == "ready":
            self.info = msg[1]
            self.sr = int(self.info.get("sr", 24000))
            self._post(self.ready.set)
            log.info("TTS: ready — %s on %s, %d Hz, %.1fs after spawn",
                     self.info.get("engine"), self.info.get("device"), self.sr,
                     time.time() - self.started_at)
        elif op == "log":
            getattr(log, msg[1], log.info)("TTS worker: %s", msg[2])
        elif op == "voice_ok":
            self.voice_ok = True
            self.voice_error = ""
            if msg[2] > 0:
                log.info("TTS: voice conditioned in %.0f ms (%s)", msg[2], msg[1] or "built-in")
            if getattr(self, "want_lines", None):                    # A15.1: "Let me look." / "Sorry." / work lines follow the new voice
                self._post(self.prerender, list(self.want_lines))
        elif op == "voice_err":
            self.voice_ok = False
            self.voice_error = msg[2]
            log.warning("TTS: voice failed (%s): %s — using built-in voice", msg[1], msg[2])
        elif op == "engine_ok":
            info = msg[2]
            self.engine = msg[1]
            self.info = {**self.info, **info}
            self.sr = int(info.get("sr", self.sr))
            self.swapping = ""
            if getattr(self, "want_lines", None):
                self._post(self.prerender, list(self.want_lines))
            log.info("TTS: engine now %s (%s)", msg[1], "already loaded — instant" if info.get("hot")
                     else f"loaded + warmed in the background in {info.get('load_s')}s, no downtime")
        elif op == "engine_err":
            self.swapping = ""
            self.swap_error = {"to": msg[1], "error": str(msg[2])[:300], "at": time.strftime("%H:%M:%S")}   # D4 step 3: Tune error state
            log.warning("TTS: could not switch to %s: %s — keeping %s", msg[1], msg[2], self.engine)
        elif op == "warm_ok":
            ms = msg[1]
            key, pcm, audio_s = (msg[2], msg[3], msg[4]) if len(msg) > 4 else (None, None, 0.0)
            if ms >= 0:
                if key and pcm:
                    self.greeting = (tuple(key), pcm, audio_s)
                log.info("TTS: warm in %.0f ms%s", ms, f" (greeting pre-rendered, {audio_s:.1f}s)" if pcm else "")
            self._post(self.warmed.set)
        elif op == "prerender_ok":
            _, key, pcm, audio_s, ms = msg
            self.lines[tuple(key)] = (pcm, audio_s)
            if len(self.lines) > 32:
                self.lines.pop(next(iter(self.lines)))
            log.info("TTS: line pre-rendered in %.0f ms (%.1fs): %r", ms, audio_s, key[0][:40])
        elif op in ("parked", "unparked"):
            if op == "unparked":
                self.parked = False
            log.info("TTS: voice %s in %.0f ms (%d modules)", "parked on the CPU" if op == "parked" else "back on the GPU",
                     msg[1], msg[2])
            self._post(self._park_done, {"ok": True, "ms": msg[1], "modules": msg[2]})
        elif op == "park_err":
            log.warning("TTS: park/unpark failed: %s", msg[1])
            self._post(self._park_done, {"ok": False, "error": msg[1]})
        elif op == "error" and msg[1] == 0:
            self.load_error = msg[3]
            log.error("TTS worker: %s", msg[3])
            self._post(self.ready.set)   # unblock waiters; they check load_error
            self._post(self.warmed.set)
        self._post(self.on_event, msg)
