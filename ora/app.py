"""
FastAPI shell: boots the engines, serves the page, owns the WebSocket.

Boot order (wall time is what matters):
    log → settings → archive v1 files → spawn TTS worker (loads in parallel)
    → VAD → STT → STT warm → wait TTS ready → TTS warm → memory summary
    (background) → health loop → ready → open browser
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import shutil
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, episodes, escalate, keystore, log as logmod, memlegacy, memory, memtab, settings, vision
from .claude import ClaudeClient
from .advisor import Advisor
from .health import Health
from .llm import Brain
from .session import Session
from .stt import Stt
from .studio import Studio
from .tts import TtsProxy
from .vad import Silero

log = logging.getLogger("ora.app")

STATIC = config.ROOT / "static"
V1_FILES = [
    "server.py", "engines.py", "llm.py", "memory.py", "config.py", "settings.py",
    "health.py", "autotune.py", "retune.py", "retune.bat", "diagnose.py",
    "diagnose.bat", "repair.py", "logging_setup.py", "logtee.py", "voices_sync.py",
    "vision.py", "avatar_setup.py", "avatar_catalog.py", "avatar_gestures.py",
    "preflight.py", "runcheck.py", "avatar", "VRMA", "_test", "__pycache__",
    "static/visemes.js",
]


def _ui_build() -> str:
    """Fingerprint of the browser files. A tab left open across an ORA restart
    reconnects with its old JavaScript; hello carries this so it reloads itself."""
    try:
        return format(int(max(p.stat().st_mtime for p in STATIC.rglob("*") if p.is_file())), "x")
    except Exception:
        return str(int(time.time()))


class Engines:
    def __init__(self):
        self.vad = Silero()
        self.stt = Stt()
        self.llm = Brain()                    # A18: Ollama (default) or LM Studio, switchable live
        self.tts: Optional[TtsProxy] = None
        self.health: Optional[Health] = None
        self.advisor: Optional[Advisor] = None
        self.watchdog = None
        self.studio: Optional[Studio] = None
        self.claude = ClaudeClient()          # A7: key from Credential Manager, spend ledger, SSE stream
        from .workmode import WorkMode
        self.work = WorkMode(self)            # A11: voice ⇄ big-model swap, one state for the whole GPU
        from .speaker import Speaker
        self.speaker = Speaker()
        self.interview = None                 # A10.2b: set at boot once the archive is scheduled
        self.sessions: dict[str, Session] = {}
        self.ready = False
        self.boot_t0 = time.time()
        self.restart_lock = asyncio.Lock()
        self.ui_build = _ui_build()

    # ---- TTS event fan-out ---------------------------------------------------
    def on_tts_event(self, msg: tuple) -> None:
        op = msg[0]
        if op == "crash":
            asyncio.get_running_loop().create_task(self._tts_crashed(msg[1] if len(msg) > 1 else None))
            return
        if op in ("engine_ok", "engine_err"):
            asyncio.get_running_loop().create_task(self._engine_swapped(msg))
            return
        if op == "clause0":
            asyncio.get_running_loop().create_task(self._hear_back(*msg[1:4]))
            return
        if op in ("audio", "done", "skipped", "error"):
            turn_id = msg[1]
            for s in list(self.sessions.values()):
                if s.turn is not None and s.turn.id == turn_id:
                    asyncio.get_running_loop().create_task(s.on_tts_event(msg))
                    return

    async def _hear_back(self, turn: int, text: str, path: str) -> None:
        """First-word diagnosis: run ORA's own Whisper over the raw render of a
        reply's first clause. Word missing here = the voice model dropped it;
        present here but not heard = playback / the output device."""
        try:
            import re
            import wave
            import numpy as np
            with wave.open(path, "rb") as w:
                sr = w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if sr != config.SAMPLE_RATE:
                n = int(round(x.size * config.SAMPLE_RATE / sr))
                x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
            x = np.concatenate([np.zeros(config.SAMPLE_RATE * 3 // 10, np.float32), x])   # Whisper itself needs a lead-in
            heard = (await self.stt.transcribe(x)).strip()
            words = lambda t: re.findall(r"[a-z0-9']+", t.lower())
            want, got = words(text), words(heard)
            ok = bool(want) and bool(got) and got[0] == want[0]
            (log.info if ok else log.warning)("clause 0 t%s heard back: %r (asked %r) — first word %s",
                                              turn, heard[:80], text[:80], "present" if ok else "MISSING or changed")
        except Exception as exc:
            log.info("clause 0 hear-back skipped: %s", exc)

    async def _engine_swapped(self, msg: tuple) -> None:
        if msg[0] == "engine_ok":
            info = msg[2]
            text = (f"Voice engine: {msg[1]}." if info.get("hot")
                    else f"Voice engine: {msg[1]} — loaded in {info.get('load_s')}s while I kept talking.")
            level = "info"
            if self.watchdog is not None:
                try:
                    self.watchdog.samples.clear()      # memory stepped up on purpose; not a leak
                except Exception:
                    pass
        else:
            text, level = f"Couldn't switch the voice engine to {msg[1]}: {msg[2][:120]}. Still on {self.tts.engine}.", "warn"
        for s in list(self.sessions.values()):
            await s.notice(text, level)
            await s.send_json({"type": "health", **self.health.payload()})

    async def _tts_crashed(self, code=None) -> None:
        # Closing the console kills the worker a beat before the server; don't
        # spend a 3 GB respawn on the way out. A real crash still restarts.
        await asyncio.sleep(1.5)
        if self.tts.alive():
            return
        async with self.restart_lock:
            for s in list(self.sessions.values()):
                await s.notice("The voice engine crashed — restarting it.", "error")
                await s.abort_turn("tts crash")
            # O4 #17: the limit is for crash loops — 4 crashes spread over days used to leave
            # the voice dead for good. Ten healthy minutes since the last crash starts over.
            now = time.time()
            if now - getattr(self.tts, "last_crash_at", 0.0) > 600:
                self.tts.restarts = 0
                self.tts.crashes = []
            self.tts.last_crash_at = now
            self.tts.crashes = (list(getattr(self.tts, "crashes", [])) + [{"at": time.strftime("%H:%M:%S"), "code": code}])[-3:]
            self.tts.restarts += 1
            if self.tts.restarts > 3:
                log.error("TTS worker crashed %d times — not restarting", self.tts.restarts)
                return
            await self.restart_tts()

    async def restart_tts(self) -> None:
        # O4 #6: a turn mid-reply would wait on audio from the dying worker and sit in
        # "speaking" until the 90 s turn watchdog — end it now
        for s in list(self.sessions.values()):
            try:
                if s.turn is not None:
                    await s.abort_turn("voice restart")
            except Exception as exc:
                log.debug("restart_tts: abort on %s: %s", getattr(s, "id", "?"), exc)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.tts.start)
        ok = await self.tts.wait_ready()
        if not ok or self.tts.load_error:
            for s in list(self.sessions.values()):
                await s.notice(f"Voice engine failed to start: {self.tts.load_error or 'timeout'}", "error")
            return
        if config.TTS_WARMUP:
            self.tts.warm()
        _prerender_fillers()
        for s in list(self.sessions.values()):
            await s.notice(f"Voice engine ready ({self.tts.engine}).")
            await s.send_json({"type": "health", **self.health.payload()})


engines = Engines()

# ---- A4 O3: stopping -------------------------------------------------------
_server = None                       # uvicorn.Server, set in main()
_stop = {"t0": None, "reason": ""}
_stopped = threading.Event()         # set at the very end of the lifespan shutdown


def request_stop(reason: str) -> None:
    """Ask the server to shut down cleanly. Safe from any thread (console handler, HTTP)."""
    if _stop["t0"] is not None:
        return
    _stop["t0"], _stop["reason"] = time.monotonic(), reason
    log.info("stop requested: %s", reason)
    if engines.tts is not None:
        engines.tts.shutting_down = True
    if _server is not None:
        _server.should_exit = True


def _archive_v1() -> None:
    """Move the v1 tree out of the way, once. Never deletes anything."""
    root = config.ROOT
    present = [n for n in V1_FILES if (root / n).exists() and n != "__pycache__"]
    if not present:
        return
    dest = root / "_v1_archive"
    dest.mkdir(exist_ok=True)
    moved = []
    for n in present:
        try:
            (dest / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root / n), str(dest / n))
            moved.append(n)
        except Exception as exc:
            log.warning("could not archive %s: %s", n, exc)
    if moved:
        log.info("archived v1 files to _v1_archive/: %s", ", ".join(moved))


def _open_browser(url: str) -> None:
    def work():
        time.sleep(0.4)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=work, daemon=True).start()


def _turn_active() -> bool:
    """A10.2 episode worker: is any session mid-turn?"""
    return any(s.turn is not None for s in list(engines.sessions.values()))


def _idle_for() -> float:
    """A10.2 episode worker: seconds since Grant last spoke/typed in any session (inf with none open)."""
    ss = list(engines.sessions.values())
    if not ss:
        return float("inf")
    return time.time() - max(getattr(s, "last_activity", 0.0) for s in ss)


async def _boot(loop: asyncio.AbstractEventLoop) -> None:
    """Everything slow. Runs as a task so the HTTP server (and the splash)
    are up within milliseconds of launch."""
    phases: dict[str, float] = {}
    mark = [time.time()]

    def phase(name: str) -> None:
        now = time.time()
        phases[name] = round(now - mark[0], 1)
        mark[0] = now

    try:
        # 1. TTS worker first. It imports torch/chatterbox on the CPU (several
        #    seconds) and holds its first CUDA call until the ears are warm (max
        #    6 s) — hedge against the 0.3 s vs 20 s STT warm-ups seen on 9/22.
        engines.health.stage = "loading voice"
        await loop.run_in_executor(None, lambda: engines.tts.start(hold_gpu=True))
        # A18: start Ollama if needed + load the live brain, overlapping the ear/voice loads
        llm_start = loop.create_task(_brain_start(), name="ora-llm-start")
        phase("spawn")

        # 2. VAD + STT in the server process, GPU to themselves
        engines.health.stage = "loading ears"
        t0 = time.time()
        try:
            await loop.run_in_executor(None, engines.vad.load)
            await engines.stt.run(engines.stt.load)
            await engines.stt.run(engines.stt.warmup)
        finally:
            engines.tts.release_gpu()                    # never leave the worker parked (it also times out on its own)
        log.info("ears ready in %.1fs", time.time() - t0)
        phase("ears")
        if engines.speaker.load_profile():               # voiceprint on file → load the matcher in the background
            loop.create_task(engines.speaker.ensure_loaded(), name="ora-speaker-load")

        # 3. wait for the voice
        engines.health.stage = "warming voice"
        ok = await engines.tts.wait_ready()
        phase("voice_load")
        if not ok or engines.tts.load_error:
            log.error("TTS worker did not become ready: %s", engines.tts.load_error or "timeout")
            engines.health.error = f"The voice engine failed to start: {engines.tts.load_error or 'timed out'}"
        elif config.TTS_WARMUP:
            # warm-up renders the greeting; finish it before "ready" so the first
            # thing ORA says is instant and never races a cold engine
            engines.tts.warm()
            if not await engines.tts.wait_warm(30.0):
                log.warning("TTS warm-up still running after 30 s — continuing")
            _prerender_fillers()
        phase("voice_warm")

        # 4. brain (non-fatal): A18 waits for the warm load so the first turn never pays a cold one
        engines.health.stage = "starting the brain"
        boot_llm = await llm_start
        llm_state = boot_llm.get("probe") or {}
        _log_brain_boot(boot_llm)
        phase("llm_probe")
        engines.archive_boot = loop.run_in_executor(None, memory.start_archive)   # A10: ora.db + vectors, off the loop
        episodes.start(engines.llm, memory, loop, turn_active=_turn_active, idle_for=_idle_for)   # A10.2: idle-time only
        _start_interview_engine(loop)                                         # A10.2b: first-run interview

        engines.health.start()
        engines.watchdog.start()
        loop.create_task(_keep_llm_warm(), name="ora-llm-keepwarm")
        engines.health.boot_s = round(time.time() - engines.boot_t0, 1)
        engines.health.ready = True
        engines.health.stage = "ready"
        engines.ready = True
        log.info("ready in %.1fs — http://%s:%d", engines.health.boot_s, config.HOST, config.PORT)
        log.info("boot phases (s): %s", ", ".join(f"{k} {v}" for k, v in phases.items()))
        # 5. advisor after ready (was ~5 s on the boot path): measure the loaded
        #    model, auto-tune if on, then watch for model changes
        engines.advisor_boot = loop.create_task(_advisor_boot_pass(), name="ora-advisor-boot")
        logmod.environment_snapshot({"llm_model": llm_state.get("model", ""), "llm_backend": _brain_name(), "tts": engines.tts.info,
                                     "stt": f"{engines.stt.model_name} {engines.stt.device}/{engines.stt.compute}",
                                     "run_log": str(logmod.run_log_path)})
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.exception("boot failed")
        engines.health.stage = "failed"
        engines.health.error = f"Startup failed: {exc}"


def _brain_name() -> str:
    fn = getattr(engines.llm, "name", None)
    return fn() if callable(fn) else "LM Studio"


async def _brain_start() -> dict:
    """A18 Brain.start(); a bare client (tests, old fakes) is just probed."""
    if hasattr(engines.llm, "start"):
        return await engines.llm.start("boot")
    return {"backend": "lmstudio", "ensure": None, "probe": await engines.llm.probe(), "warm": None}


def _log_brain_boot(b: dict) -> None:
    """A18 boot lines: what the brain's server did, which model, how long the warm load took."""
    name = _brain_name()
    ens, st, w = b.get("ensure") or {}, b.get("probe") or {}, b.get("warm") or {}
    if ens:
        if ens.get("ok"):
            log.info("LLM: Ollama v%s %s in %.0f ms", ens.get("version"),
                     f"started by ORA ({ens.get('exe')})" if ens.get("started") else "already running", ens.get("ms", 0))
        else:
            log.warning("LLM: %s — turns will say “%s” until it answers", ens.get("error"), config.BRAIN_DOWN_LINE)
            return
    if not st.get("ok"):
        if b.get("backend") == "lmstudio":
            log.warning("LLM: LM Studio not answering at %s — start its server and load a model", config.LLM_BASE_URL)
        else:
            log.warning("LLM: %s not answering: %s", name, st.get("error"))
        return
    if b.get("backend") == "lmstudio":
        if st.get("loaded"):
            log.info("LLM: using %s (loaded in LM Studio: %s)", st["model"], ", ".join(st["loaded"]))
        else:
            log.warning("LLM: nothing is loaded in LM Studio; will request %s and LM Studio will load it on the "
                        "first turn (slow). Load your 8B in LM Studio or set Tune > Brain > Model.", st["model"])
    elif w.get("ok"):
        log.info("LLM: using %s on Ollama (%s, ctx %s) — %s", w.get("model"), st.get("model_type") or "?",
                 int(getattr(config, "OLLAMA_CTX", 8192)),
                 "already loaded" if w.get("already") else f"loaded in {w.get('ms', 0):.0f} ms")
    else:
        log.warning("LLM: Ollama couldn't load %s: %s", w.get("model") or st.get("model") or "a model", w.get("error"))
    if st.get("warning"):
        log.warning("LLM: %s", st["warning"])


async def _advisor_boot_pass() -> None:
    try:
        r = await engines.advisor.run(reason="boot")
        if r.get("applied") and r["applied"]["applied"]:
            log.info("auto-tune at boot: %s tier — %s", r["applied"]["tier"], r["applied"]["applied"])
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.warning("advisor boot pass failed: %s", exc)
    engines.advisor.start()
    await _vision_prewarm("boot")


@contextlib.asynccontextmanager
def _loop_exception(loop: asyncio.AbstractEventLoop, ctx: dict) -> None:
    """O4 #30: Windows' proactor logs ConnectionResetError [WinError 10054] from
    _call_connection_lost at ERROR whenever a browser tab drops its socket — harmless
    noise. Everything else goes to the default handler unchanged."""
    if is_proactor_reset_noise(ctx):
        log.debug("asyncio: peer reset a connection (ignored): %s", ctx.get("exception"))
        return
    loop.default_exception_handler(ctx)


def is_proactor_reset_noise(ctx: dict) -> bool:
    exc = ctx.get("exception")
    if not isinstance(exc, (ConnectionResetError, ConnectionAbortedError)):
        return False
    where = f"{ctx.get('message', '')} {ctx.get('handle', '')} {ctx.get('source_traceback', '')}"
    return "_call_connection_lost" in where or "_ProactorBasePipeTransport" in where


async def lifespan(app: FastAPI):
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(_loop_exception)
    logmod.setup()
    import platform
    log.info("ORA Chatterbox v%s starting — pid %d, python %s, %s, cwd %s",
             config.VERSION, os.getpid(), platform.python_version(), platform.platform(), os.getcwd())
    applied = settings.load()
    if applied:
        log.info("settings.json: %d value(s) applied", len(applied))
    # A4 O4: only what differs from the code defaults (the full list is in logs/install/environment-latest.txt)
    diff = {k: ("***" if k == "LLM_API_KEY" else v) for k, v in config.changed_from_defaults().items() if k != "SYSTEM_PROMPT"}
    log.info("config: %d value(s) differ from the defaults%s", len(diff), f": {diff}" if diff else "")
    _archive_v1()
    memory.ensure_dirs()
    from . import fonts
    if not fonts.have_fonts():
        loop.run_in_executor(None, fonts.fetch)      # best-effort, off the boot path

    from .watchdog import Watchdog, reap_orphans
    reaped = reap_orphans()                          # voice engine left by a crashed previous run
    engines.tts = TtsProxy(loop, engines.on_tts_event)
    engines.watchdog = Watchdog(engines)
    engines.watchdog.reaped = reaped
    engines.health = Health(engines.llm, engines.tts, engines.stt)
    engines.health.watchdog = engines.watchdog
    engines.health.speaker = engines.speaker
    engines.health.claude_status = claude_status
    engines.advisor = Advisor(engines)
    engines.studio = Studio(engines)
    engines.advisor.on_effects = lambda applied, effects: _serial(_after_settings(None, applied, effects))
    engines.health.stage = "starting"
    boot = loop.create_task(_boot(loop), name="ora-boot")
    if config.AUTO_OPEN_BROWSER:
        _open_browser(f"http://{config.HOST}:{config.PORT}")
    try:
        yield
    finally:
        if _stop["t0"] is None:                       # Ctrl+C (uvicorn's own signal handler)
            _stop["t0"], _stop["reason"] = time.monotonic(), "Ctrl+C"
        log.info("shutting down (%s)", _stop["reason"])
        if engines.tts is not None:
            engines.tts.shutting_down = True
        for t in (boot, getattr(engines, "advisor_boot", None)):
            if t is not None and not t.done():
                t.cancel()
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await t
        with contextlib.suppress(Exception):
            await episodes.stop()                    # A10.2: drop an in-flight build (it requeues next launch)
        with contextlib.suppress(Exception):
            if getattr(engines, "interview", None) is not None:
                await engines.interview.close()      # A10.2b: an unfinished distill reruns next launch
        for s in list(engines.sessions.values()):
            with contextlib.suppress(Exception):
                await s.close()
        with contextlib.suppress(Exception):
            await engines.studio.close()             # a job mid-paint hands the GPU back first
        with contextlib.suppress(Exception):
            await engines.work.shutdown()            # A11: LM Studio gets the live brain back
        with contextlib.suppress(Exception):
            await engines.health.stop()
        with contextlib.suppress(Exception):
            await engines.advisor.stop()
        with contextlib.suppress(Exception):
            await engines.watchdog.stop()
        with contextlib.suppress(Exception):
            await loop.run_in_executor(None, engines.tts.stop)
        with contextlib.suppress(Exception):
            await engines.llm.aclose()
        with contextlib.suppress(Exception):
            await engines.claude.aclose()
        with contextlib.suppress(Exception):
            await loop.run_in_executor(None, memory.stop_archive)
        log.info("stopped cleanly in %d ms (%s)", (time.monotonic() - _stop["t0"]) * 1000, _stop["reason"])
        logmod.shutdown()
        _stopped.set()


app = FastAPI(title="ORA Chatterbox", version=config.VERSION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.middleware("http")
async def _fresh_ui(request, call_next):
    """Browser files are revalidated on every load (local server, cheap) so an
    updated ORA never runs yesterday's app.js."""
    resp = await call_next(request)
    if request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.get("/")
async def index():
    return FileResponse(str(STATIC / "index.html"), headers={"Cache-Control": "no-store"})


@app.post("/api/shutdown")
async def api_shutdown(request: Request):
    """run.bat asks a running ORA to close before starting a new one (instead of taskkill /F).
    Local only, and the custom header makes a browser page unable to call it (CORS preflight)."""
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost") or request.headers.get("x-ora-quit") != "1":
        return JSONResponse({"ok": False}, status_code=403)
    asyncio.get_running_loop().call_later(0.2, request_stop, "asked to close (relaunch)")
    return JSONResponse({"ok": True, "pid": os.getpid()})


@app.get("/api/status")
async def status():
    body = engines.health.payload() if engines.health else {"ready": False, "stage": "starting"}
    if engines.work.active or engines.work.busy:
        body = dict(body, work_mode=engines.work.status())
    return JSONResponse(body)


_IMG_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
              ".gif": "image/gif", ".bmp": "image/bmp"}


@app.get("/api/image/{iid}")
async def image_file(iid: str):
    rec = engines.studio.get(iid) if engines.studio else None
    if not rec or not Path(rec["file"]).is_file():
        return JSONResponse({"ok": False, "error": "no such image"}, status_code=404)
    p = Path(rec["file"])
    return FileResponse(str(p), media_type=_IMG_TYPES.get(p.suffix.lower(), "application/octet-stream"),
                        headers={"Cache-Control": "private, max-age=86400"})


@app.post("/api/image/upload")
async def image_upload(request: Request):
    """Raw image bytes (drag-and-drop or paste into Talk) -> the next edit's source."""
    try:
        data = await request.body()
        from urllib.parse import unquote
        rec = engines.studio.register_upload(data, unquote(request.headers.get("x-filename", "")))
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    msg = {"type": "image_source", "id": rec["id"], "url": f"/api/image/{rec['id']}", "name": rec["name"]}
    for s in list(engines.sessions.values()):
        await s.send_json(msg)
    return JSONResponse({"ok": True, **msg})


@app.post("/api/image/{iid}/reveal")
async def image_reveal(iid: str):
    """Show the file in Explorer (the browser can't open local folders)."""
    rec = engines.studio.get(iid) if engines.studio else None
    if not rec or not Path(rec["file"]).is_file():
        return JSONResponse({"ok": False, "error": "no such image"}, status_code=404)
    import subprocess
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(Path(rec["file"]))])
        else:
            subprocess.Popen(["xdg-open", str(Path(rec["file"]).parent)])
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return JSONResponse({"ok": True, "file": rec["file"]})


@app.get("/api/settings")
async def get_settings():
    return JSONResponse(settings.schema_payload())


@app.get("/api/voices")
async def get_voices():
    return JSONResponse(settings.list_voices())


@app.get("/api/diagnostics")
async def diagnostics():
    """Copy Diagnostics: last 200 log lines + version/OS/config."""
    import platform
    head = [f"ORA Chatterbox v{config.VERSION}", f"python {platform.python_version()} on {platform.platform()}",
            f"session {logmod.RUN_STAMP}", f"root {config.ROOT}", ""]
    cfg = [f"{k}={v}" for k, v in sorted(config.snapshot().items()) if k not in ("LLM_API_KEY", "SYSTEM_PROMPT")]
    health = engines.health.payload() if engines.health else {}
    body = head + ["[config]"] + cfg + ["", "[health]", json.dumps(health, indent=1), "", "[log tail]"] + logmod.tail(200)
    return JSONResponse({"text": "\n".join(body)})


@app.post("/api/open_logs")
async def open_logs():
    """Open the logs folder in Explorer (Windows) / the file manager."""
    folder = str(logmod.LOG_DIR)
    try:
        if hasattr(os, "startfile"):
            os.startfile(folder)      # type: ignore[attr-defined]
        else:
            import subprocess
            subprocess.Popen(["xdg-open", folder])
        return JSONResponse({"ok": True, "path": folder})
    except Exception as exc:
        return JSONResponse({"ok": False, "path": folder, "error": str(exc)})


# ============================================================================
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    if not engines.ready:
        await ws.send_text(json.dumps({"type": "notice", "level": "warn",
                                       "text": f"Still starting ({engines.health.stage if engines.health else 'boot'})…"}))
        # O4 #23: this wait used to spin forever after a failed boot or a closed tab
        n = 0
        while not engines.ready:
            await asyncio.sleep(0.5)
            n += 1
            if engines.health and engines.health.stage == "failed":
                with contextlib.suppress(Exception):
                    await ws.send_text(json.dumps({"type": "notice", "level": "error",
                                                   "text": engines.health.error or "ORA failed to start — see logs/app.log."}))
                    await ws.close()
                return
            if n % 4 == 0:            # a closed tab only shows up when a send fails
                try:
                    await ws.send_text(json.dumps({"type": "boot", "stage": engines.health.stage if engines.health else "boot"}))
                except Exception:
                    return
    cid = f"{id(ws):x}"
    session = Session(ws, engines, cid)
    engines.sessions[cid] = session
    engines.health.listeners.add(session)
    engines.advisor.listeners.add(session)
    log.info("client connected (%s); %d session(s)", cid, len(engines.sessions))
    try:
        await session.hello()
        await session.send_json({"type": "health", **(await engines.health.refresh(force_llm=True))})
        if getattr(engines.llm, "problem", ""):  # A18: Ollama isn't running and ORA couldn't start it
            await session.notice(f"{_brain_name()} isn't running and ORA couldn't start it — {engines.llm.problem}. "
                                 "ORA keeps trying; start it yourself or fix Tune › Advanced › Ollama program path.", "warn")
        await session.send_json(engines.advisor.payload())
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                session.feed_audio(data)
                continue
            text = msg.get("text")
            if text:
                try:
                    obj = json.loads(text)
                except Exception:
                    continue
                if obj.get("type") in _INLINE_CONTROLS:
                    await handle_control(session, obj)
                else:
                    _spawn_control(session, obj)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("client %s: %s", cid, exc)
    finally:
        engines.health.listeners.discard(session)
        engines.advisor.listeners.discard(session)
        engines.sessions.pop(cid, None)
        await session.close()
        log.info("client disconnected (%s)", cid)


# Controls that finish in milliseconds run inline. Everything else (settings,
# presets, voice/engine restarts, advisor bench, enrollment, memory I/O, greet
# waiting on warm-up) runs as a task, serialized in arrival order, so the socket
# keeps reading mic audio — a 28 s engine restart used to freeze ORA's ears.
_INLINE_CONTROLS = {"mic", "text", "say", "stop", "reset", "playback", "log", "ui", "look_frame", "look_failed", "look_status"}
# Only controls that change engine/settings state queue behind each other;
# greet / enrollment / memory reads never wait on (or hold up) a settings change.
_SERIAL_CONTROLS = {"settings", "advisor_run", "advisor_apply", "advisor_auto", "advisor_release",
                    "preset_save", "preset_delete", "preset_apply", "watchdog_recycle", "voiceprint_delete"}
_control_lock = asyncio.Lock()
_in_control = contextvars.ContextVar("ora_in_control", default=False)


async def _serial(coro):
    """Run a settings side-effect in the same queue the controls use. Re-entrant:
    advisor_run already holds the queue when its auto-apply fires on_effects."""
    if _in_control.get():
        return await coro
    async with _control_lock:
        tok = _in_control.set(True)
        try:
            return await coro
        finally:
            _in_control.reset(tok)


def _spawn_control(s: Session, obj: dict) -> None:
    serial = obj.get("type") in _SERIAL_CONTROLS

    async def body():
        if s.closed:
            return
        try:
            await handle_control(s, obj)
        except Exception as exc:
            log.warning("control %s failed: %s", obj.get("type"), exc, exc_info=True)
            try:
                await s.notice(f"That change hit an error: {exc}", "error")
            except Exception:
                pass

    async def run():
        if serial:
            async with _control_lock:
                _in_control.set(True)          # task-local: this task's context only
                await body()
        else:
            await body()
    asyncio.get_running_loop().create_task(run(), name=f"ora-control-{obj.get('type')}")


# ---- A4 O2: keep the LM Studio model resident -----------------------------------
async def _vision_prewarm(why: str) -> None:
    """A12: one tiny picture through the live brain so the first real look is warm (V0: a cold
    first picture took 8.7 s to first token vs ~2.1 s warm). Once per loaded model; skipped
    mid-turn, while painting and in work mode."""
    try:
        if not (config.VISION_ENABLED and config.VISION_PREWARM) or not engines.ready or engines.llm is None:
            return
        llm = engines.llm
        model = llm.model()
        if not model or getattr(llm, "pin", "") or llm.model_type(model) != "vlm":
            return
        tag = f"{model}#{getattr(llm, 'load_count', 0) or 0}"     # R2: Ollama reloads (re-warm, paint) → cold encoder
        if getattr(engines, "vision_warm", "") == tag:
            return
        if any(s.turn is not None for s in list(engines.sessions.values())) or (engines.studio and engines.studio.busy()):
            return
        engines.vision_warm = tag
        ms = await vision.prewarm(llm)
        if ms is None:
            engines.vision_warm = ""
            log.info("vision: pre-warm of %s failed (%s busy or not answering) — will retry", model, _brain_name())
        else:
            log.info("vision: pre-warmed %s in %.0f ms (%s)", model, ms, why)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        log.debug("vision pre-warm: %s", exc)


async def _keep_llm_warm() -> None:
    """LM Studio unloads idle JIT-loaded models (60 min default); the next turn then
    pays a multi-second reload. Ping with 1 token after LLM_KEEPWARM_MIN idle minutes."""
    while True:
        await asyncio.sleep(60)
        await _vision_prewarm("model changed")          # A12: no-op unless the live model has never seen a picture
        try:
            mins = float(config.LLM_KEEPWARM_MIN or 0)
            if mins <= 0 or not engines.ready:
                continue
            if any(s.turn is not None for s in list(engines.sessions.values())):
                continue
            if (engines.studio and engines.studio.busy()) or time.time() - engines.llm.last_used < mins * 60:
                continue
            ms = await engines.llm.keep_warm(memory.compose_system_prompt())
            if ms is None:
                log.info("LLM keep-warm: %s didn't answer (not running?)", _brain_name())
            else:
                log.info("LLM keep-warm: %.0f ms%s", ms, " — model was cold (reloaded)" if ms > 1500 else "")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.debug("keep-warm loop: %s", exc)


# ---- A7: Claude key + spend ------------------------------------------------------
def claude_status() -> dict:
    """Safe for every browser: never contains the key."""
    st = keystore.status()
    summ = engines.claude.ledger.summary()
    return {"enabled": bool(config.A7_ENABLED), "model": config.A7_MODEL, "key_saved": st["saved"],
            "key_store": st["backend"], "key_error": st["error"], "month": summ["month"],
            "month_usd": summ["usd"], "cap": summ["cap"], "calls": summ["calls"]}


def _prerender_fillers() -> None:
    """Short fixed lines rendered while the voice is idle: the barge-in apology always,
    the A7 fillers when a Claude key is saved. One list — a newer request replaces the old."""
    if engines.tts is None or not hasattr(engines.tts, "prerender"):
        return
    lines = [config.BARGE_APOLOGY] if (config.BARGE_APOLOGY or "").strip() else []
    if (getattr(config, "BRAIN_DOWN_LINE", "") or "").strip():
        lines.append(config.BRAIN_DOWN_LINE)           # A18: said at once when the brain's server doesn't answer
    if config.VISION_ENABLED and (config.VISION_LOOK_LINE or "").strip():
        lines.append(config.VISION_LOOK_LINE)          # A12: plays the instant a look starts
    lines += [x for x in (config.WORK_BUSY_LINE, config.WORK_GIVE_UP_LINE, config.WORK_LOAD_FAIL_LINE)
              if (x or "").strip()]                    # A15.1: spoken while the voice is parked for work mode
    if config.A7_ENABLED and keystore.status()["saved"]:
        lines += list(escalate.FILLERS) + ([escalate.SEARCH_LINE] if escalate.search_enabled() else [])
    if lines:
        try:
            engines.tts.prerender(lines)
        except Exception as exc:                      # never let a pre-render request break boot
            log.warning("pre-render request failed: %s", exc)


def _start_interview_engine(loop) -> None:
    from .interview import Interview
    try:
        iv = Interview(memory.archive_db, engines.llm, profile_path_fn=memory.profile_path, log_fn=memory._profile_log)
    except Exception:
        log.exception("interview: could not set up — skipped")
        return
    engines.interview = iv

    def changed() -> None:
        loop.call_soon_threadsafe(lambda: loop.create_task(_broadcast_interview()))
    iv.on_change = changed

    async def resume_distill() -> None:                 # sections answered but not yet in profile.md
        boot = getattr(engines, "archive_boot", None)
        if boot is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait({boot}, timeout=30)
        await asyncio.sleep(20)
        with contextlib.suppress(Exception):
            for sid in iv.dirty_sections():
                log.info("interview: %s has answers not yet in profile.md — distilling", sid)
                iv.queue_distill(sid)
    loop.create_task(resume_distill(), name="ora-interview-resume")


async def _broadcast_interview() -> None:
    iv = getattr(engines, "interview", None)
    if iv is None:
        return
    payload = {"type": "interview", **iv.status()}
    for other in list(engines.sessions.values()):
        await other.send_json(payload)


async def _broadcast_claude(extra: Optional[dict] = None) -> None:
    payload = {"type": "claude_status", **claude_status(), **(extra or {})}
    for other in list(engines.sessions.values()):
        await other.send_json(payload)


async def claude_key_set(s: Session, raw: str) -> None:
    try:
        info = keystore.set_api_key(raw)
    except keystore.SecretError as exc:
        await s.notice(f"Claude key not saved: {exc}", "warn")
        await s.send_json({"type": "claude_status", **claude_status(), "verify": {"ok": False, "kind": "bad_key", "detail": str(exc)}})
        return
    v = await engines.claude.verify_key()
    if v.get("ok"):
        log.info("Claude key verified (%s listed: %s)", config.A7_MODEL, v.get("model_listed"))
        msg = "Claude key saved and verified."
        if not v.get("model_listed"):
            msg += f" Note: {config.A7_MODEL} isn't in this key's model list — check Tune › Brain › Claude model."
        await s.notice(msg + (f" ({info['warning']})" if info.get("warning") else ""))
        _prerender_fillers()
    else:
        log.warning("Claude key saved but the check failed: %s", v.get("kind"))
        await s.notice(f"Claude key saved, but the check failed: {v.get('spoken') or v.get('kind')}", "warn")
    v.pop("models", None)
    await _broadcast_claude({"verify": v})


async def handle_control(s: Session, obj: dict) -> None:
    t = obj.get("type")
    if t == "mic":
        await s.set_mic(bool(obj.get("on")))
    elif t == "text":
        await s.handle_text(obj.get("text", ""))
    elif t == "ui":
        await s.ui_report(obj)
    elif t == "appearance":
        settings.save_appearance(obj.get("data") or {})
        for other in list(engines.sessions.values()):        # other open tabs follow
            if other is not s:
                await other.send_json({"type": "appearance", "data": settings.appearance()})
    elif t == "claude_key_set":
        await claude_key_set(s, obj.get("key") or "")
    elif t == "claude_key_clear":
        gone = keystore.clear_api_key()
        await s.notice("Claude key removed from Windows Credential Manager." if gone else "No Claude key was saved.")
        await _broadcast_claude()
    elif t == "claude_status":
        await s.send_json({"type": "claude_status", **claude_status(),
                           **({"verify": await engines.claude.verify_key()} if obj.get("verify") else {})})
    elif t == "image_cancel":
        if engines.studio and await engines.studio.cancel("button"):
            await s.notice("Stopping the painting…")
    elif t == "say":
        await s.say(obj.get("text", ""))
    elif t == "greet":
        if config.GREETING_TEXT or s.interview_due():
            await s.greet()
    elif t == "interview_start":
        await s.start_interview()
    elif t == "interview_pause":
        if s.pause_interview():
            await s.notice("Interview paused — it picks up where you left off next time.")
    elif t == "interview_end":
        if s.pause_interview(for_good=True):
            await s.notice("Interview ended. Redo any part of it from Memory › Interview.")
    elif t == "interview_redo":
        iv = getattr(engines, "interview", None)
        if iv is not None and iv.redo(str(obj.get("section", ""))):
            await s.start_interview()
        else:
            await s.notice("Couldn't reopen that part of the interview.", "warn")
    elif t == "interview_status":
        await _broadcast_interview()
    elif t == "work_mode":
        await s.set_work(bool(obj.get("on")))
    elif t == "stop":
        await s.stop()
    elif t == "reset":
        await s.reset()
    elif t == "playback":
        await s.playback_report(obj)
    elif t == "probe":
        await s.send_json({"type": "health", **(await engines.health.refresh(force_llm=True))})
    elif t == "log":
        logging.getLogger("ora.ui").log(
            logging.WARNING if obj.get("level") == "error" else logging.INFO, "%s", obj.get("text", ""))
    elif t == "settings":
        await apply_settings(s, obj)
    elif t == "enroll_start":
        await s.enroll_start(obj.get("round"))
    elif t == "enroll_cancel":
        await s.enroll_cancel()
    elif t == "voiceprint_delete":
        gone = engines.speaker.delete_profile()
        for other in list(engines.sessions.values()):
            await other.send_speaker_status()
        left = engines.speaker.enrolled()
        await s.notice(f"Voiceprint deleted ({gone or 'none'})." + (" Another mic's print is used until you learn this one."
                       if left else " ORA answers any voice again."))
    elif t == "look_frame":                              # A12: the one camera frame ORA asked for
        await s.look_frame(obj)
    elif t == "look_failed":
        await s.look_failed(obj)
    elif t == "look_status":
        await s.look_status(obj)
    elif t == "mic_in_use":                              # A13: the browser opened a mic → that mic's print applies
        if engines.speaker.set_mic(str(obj.get("label") or "")[:200]):
            for other in list(engines.sessions.values()):
                await other.send_speaker_status()
    elif t == "speaker_status":
        await s.send_speaker_status()
    elif t == "voiceprint_stats":                        # A13 S2 panel
        await s.send_voice_stats()
    elif t == "voice_clip":
        await s.send_ignored_clip(obj.get("id"))
    elif t == "that_was_me":
        await s.that_was_me(obj.get("id"))
    elif t == "voice_learned_reset":
        await s.reset_learned()
    elif t == "watchdog_recycle":
        if engines.watchdog:
            await engines.watchdog.recycle("you asked for it", manual=True)
    elif t == "advisor_run":
        r = await engines.advisor.run(reason="manual", bench=True, auto=None)
        if r.get("skipped") == "work mode":
            await s.notice("The Advisor tunes the voice brain — say “voice mode” first, then run it.")
        elif r.get("applied") and r["applied"]["applied"]:
            await s.notice(f"Auto-tuned to the {r['applied']['tier']} tier: " + ", ".join(f"{k} {v}" for k, v in r["applied"]["applied"].items()))
        elif r.get("applied") is not None:
            await s.notice("Measured. Settings already match the recommendation.")
    elif t == "advisor_apply":
        keys = obj.get("keys")
        r = engines.advisor.apply(force_keys=list(keys) if keys else None)
        await _after_settings(s, r["applied"], set(r["effects"]))
        await s.notice(("Applied: " + ", ".join(f"{k} {v}" for k, v in r["applied"].items())) if r["applied"] else "Nothing to change.")
        await engines.advisor._push()
    elif t == "advisor_auto":
        engines.advisor.state["auto_tune"] = bool(obj.get("on"))
        settings.save_extra(engines.advisor.state)
        log.info("auto-tune %s", "on" if obj.get("on") else "off")
        await engines.advisor._push()
    elif t == "advisor_release":
        engines.advisor.release(obj.get("keys"))
        await engines.advisor._push()
    elif t == "preset_save":
        engines.advisor.save_preset(obj.get("name", ""))
        await engines.advisor._push()
    elif t == "preset_delete":
        engines.advisor.delete_preset(obj.get("name", ""))
        await engines.advisor._push()
    elif t == "preset_apply":
        r = engines.advisor.apply_preset(obj.get("name", ""))
        if r:
            await _after_settings(s, r["applied"], set(r["effects"]))
        await engines.advisor._push()
    elif t == "mem":                                                          # A10.4 Memory tab
        await _mem_op(s, obj)
    elif t == "memory_overview":
        data = await s.e.stt.run(memlegacy.overview)
        await s.send_json({"type": "memory_data", **data})
    elif t == "memory_chat":
        rows = await s.e.stt.run(memlegacy.read_chat, obj.get("name", ""))
        await s.send_json({"type": "memory_chat", "name": obj.get("name", ""), "rows": rows})
    elif t == "memory_replace":
        ok = await s.e.stt.run(memlegacy.replace_section, obj.get("kind", ""), obj.get("text", ""))
        data = await s.e.stt.run(memlegacy.overview)
        await s.send_json({"type": "memory_data", "ok": ok, **data})
    elif t == "memory_delete":
        if obj.get("name"):
            ok = await s.e.stt.run(memlegacy.delete_chat, obj["name"])
        else:
            ok = await s.e.stt.run(memlegacy.delete_entry, obj.get("kind", ""), int(obj.get("index", -1)))
        data = await s.e.stt.run(memlegacy.overview)
        await s.send_json({"type": "memory_data", "ok": ok, **data})


_MEM_OPS = {"stats", "profile", "profile_op", "profile_forget_text", "timeline", "episode_edit", "search",
            "forget_preview", "forget_about", "forget_turns", "forget_session"}


async def _mem_op(s: Session, obj: dict) -> None:
    """A10.4 Memory tab: one ws message type, op-dispatched, every call off the loop.
    Reply: {"type": "mem", "op": op, "req": <echo>, ...result}."""
    op = str(obj.get("op", ""))
    if op not in _MEM_OPS:
        await s.send_json({"type": "mem", "op": op, "req": obj.get("req"), "ok": False, "error": "Unknown memory action."})
        return
    run = s.e.stt.run
    try:
        if op == "stats":
            res = await run(memtab.stats)
        elif op == "profile":
            res = await run(memtab.profile_view)
        elif op == "profile_op":
            res = await run(memtab.profile_op, str(obj.get("action", "")), str(obj.get("section", "")),
                            int(obj.get("index", -1)), str(obj.get("expect", "")), str(obj.get("text", "")))
        elif op == "profile_forget_text":                                   # Undo on a "Remembered" line
            got = await run(memtab.remove_profile_text, str(obj.get("text", "")), "undo")
            res = {"ok": bool(got), **(got or {"error": "That line is already gone from your profile."})}
        elif op == "timeline":
            res = await run(memtab.timeline, int(obj.get("offset", 0) or 0), int(obj.get("limit", 30) or 30))
        elif op == "episode_edit":
            res = await run(memtab.episode_edit, int(obj.get("episode_id", -1)), str(obj.get("title", "")),
                            str(obj.get("summary", "")))
        elif op == "search":
            res = await run(memtab.search, str(obj.get("q", "")))
        elif op == "forget_preview":
            res = await run(memtab.preview_about, str(obj.get("about", "")))
            res = {k: v for k, v in res.items() if k not in ("turn_ids", "episode_ids")}
        elif op == "forget_about":
            res = await run(memtab.forget_about, str(obj.get("about", "")))
            if res.get("ok"):
                from . import memdb
                words = memdb.about_words(res.get("about", ""))
                s._drop_history(lambda m: memtab.mentions(m, words))
        elif op == "forget_turns":
            ids = [int(i) for i in (obj.get("ids") or [])][:500]
            rows = await run(lambda: memory.archive_db().get_turns(ids) if memory.archive_db() else [])
            res = await run(memtab.forget_turns, ids, "memory tab")
            if res.get("ok"):
                cur = memory.current_session()
                for r in rows:
                    if r["session_id"] == cur:
                        u, a = r.get("user", ""), r.get("assistant", "")
                        s._drop_history(lambda m, u=u, a=a: m in (u, a), last_pair=True)
        else:   # forget_session
            res = await run(memtab.forget_session, str(obj.get("session", "")))
    except Exception:
        log.exception("memory tab: %s failed", op)
        res = {"ok": False, "error": "That didn't work — details are in the log."}
    if op not in ("stats", "profile", "timeline", "search", "forget_preview"):
        log.info("memory tab: %s → %s", op, "ok" if res.get("ok") else f"failed: {res.get('error')}")
    await s.send_json({"type": "mem", "op": op, "req": obj.get("req"), **res})
    if res.get("ok") and op in ("profile_op", "profile_forget_text", "forget_about", "forget_turns", "forget_session"):
        await s.send_json({"type": "memory", **memory.counts()})


def _short(v) -> str:
    """Log form of a setting: paths keep their tail (the file name is what matters)."""
    s = str(v)
    return s if len(s) <= 48 else ("…" + s[-47:] if ("\\" in s or "/" in s) else s[:47] + "…")


async def apply_settings(s: Session, obj: dict) -> None:
    if obj.get("reset"):
        applied, effects = settings.apply(dict(_defaults_snapshot))
        engines.advisor.release(None)
    elif obj.get("preset"):
        r = engines.advisor.apply_preset(obj["preset"])
        applied, effects = (r.get("applied", {}), set(r.get("effects", []))) if r else ({}, set())
    else:
        applied, effects = settings.apply(obj.get("values") or {})
        if applied:
            engines.advisor.mark_user(list(applied))
    if applied:
        log.info("settings: %s", ", ".join(f"{k}={_short(v)!r}" for k, v in applied.items()))
    await _after_settings(s, applied, effects)
    await engines.advisor._push()


async def _broadcast_health(payload: dict) -> None:
    for other in list(engines.sessions.values()):
        await other.send_json(payload)


async def _broadcast_notice(text: str, level: str = "info") -> None:
    for other in list(engines.sessions.values()):
        await other.notice(text, level)


async def _after_settings(s: Optional[Session], applied: dict, effects: set) -> None:
    """Run the side effects a settings change asks for, then echo to every client.
    `s` may be None when the advisor applied settings on its own."""
    async def notice(text, level="info"):
        await (s.notice(text, level) if s else _broadcast_notice(text, level))
    if settings.E_VOICE in effects:
        engines.tts.set_voice(config.TTS_VOICE_WAV, config.TTS_EXAGGERATION)
    engine_only = set(applied) & {"tts_engine", "tts_device"} == {"tts_engine"}
    if settings.E_TTS in effects and engine_only and engines.tts.alive():
        await notice(f"Loading {config.TTS_ENGINE} in the background — {engines.tts.engine} keeps talking until it's ready.")
        engines.tts.set_engine(config.TTS_ENGINE)
    elif settings.E_TTS in effects:
        await notice("Restarting the voice engine…")
        async with engines.restart_lock:
            await engines.restart_tts()
    if settings.E_STT in effects:
        await notice("Reloading speech recognition…")
        try:
            await engines.stt.run(engines.stt.reload)
            await engines.stt.run(engines.stt.warmup)
            await notice(f"Speech recognition ready ({engines.stt.device}/{engines.stt.compute}).")
        except Exception as exc:
            await notice(f"Speech recognition reload failed: {exc}", "error")
    if settings.E_LLM in effects:
        engines.llm.reset_client()           # O4 #23: an in-flight reply finishes on the old client
        await _broadcast_health({"type": "health", **(await engines.health.refresh(force_llm=True))})
    if settings.E_BRAIN in effects:
        await _brain_changed(applied, notice)
    if settings.E_LOG in effects:
        logmod.set_level(config.LOG_LEVEL)
    if settings.E_RESTART in effects:
        await notice("That setting takes effect on the next launch.", "warn")
    payload = {"type": "settings", "values": settings.values(), "applied": applied}
    for other in list(engines.sessions.values()):
        await other.send_json(payload)


async def _brain_changed(applied: dict, notice) -> None:
    """A18: Tune › Brain › Backend (live switch) or the Ollama context (reload the live model).
    Blocked mid work mode / painting / turn — the setting goes back and he's told why."""
    brain = engines.llm
    want = brain.wanted()
    busy = ("work mode is on — say “voice mode” first" if engines.work.active or engines.work.busy else
            "an image is being painted" if (engines.studio and engines.studio.busy()) else "")
    if busy and (want != brain.serving or "ollama_ctx" in applied):
        back = {"llm_backend": brain.serving} if "llm_backend" in applied else {}
        if "ollama_ctx" in applied:
            back["ollama_ctx"] = brain.backends["ollama"].ctx_for(brain.backends["ollama"].model()) or 8192
        settings.apply(back)
        await notice(f"Can't change the brain while {busy}.", "warn")
        return
    if want != brain.serving:
        await notice(f"Switching the brain to {brain.name(want)} — freeing {brain.name()} first…")
        await _broadcast_health({"type": "health", **(await engines.health.refresh(force_llm=True))})
        r = await brain.switch()
        engines.vision_warm = ""                     # A12: the new brain's vision encoder is cold
        w = r.get("warm") or {}
        if r.get("ok"):
            await notice(f"Brain on {brain.name()}: {w.get('model')} ready"
                         + ("." if w.get("already") else f" (loaded in {w.get('ms', 0) / 1000:.1f} s)."))
        else:
            err = w.get("error") or (r.get("ensure") or {}).get("error") or (r.get("probe") or {}).get("error") or "not ready"
            await notice(f"Brain on {brain.name()}, but it isn't ready: {err}", "warn")
    elif "ollama_ctx" in applied and brain.serving == "ollama":
        be = brain.active
        model = be.model()
        be._ctx.pop(model, None)
        await notice(f"Reloading {model} with {int(config.OLLAMA_CTX)} tokens of context…")
        w = await be.warm(why="context change")
        await notice(f"{model} ready (ctx {int(config.OLLAMA_CTX)})." if w.get("ok") else f"Reload failed: {w.get('error')}",
                     "info" if w.get("ok") else "warn")
    await _broadcast_health({"type": "health", **(await engines.health.refresh(force_llm=True))})


_defaults_snapshot: dict = {}


def _capture_defaults() -> None:
    """Config defaults before settings.json is overlaid (for 'reset')."""
    global _defaults_snapshot
    _defaults_snapshot = settings.defaults()


_capture_defaults()


def claim_port(host: str, port: int, tries: int = 6, gap_s: float = 0.5):
    """Bind ORA's port before anything loads, so a second launch can't start a second
    voice engine. No SO_REUSEADDR: on Windows that lets two servers share the port."""
    import socket
    last = None
    for i in range(tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, port))
            s.set_inheritable(False)
            return s
        except OSError as exc:
            last = exc
            s.close()
            time.sleep(gap_s)
    raise last


def _ora_answers(host: str, port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> None:
    global _server
    import sys
    import uvicorn
    from . import winconsole
    url = f"http://{config.HOST}:{config.PORT}"
    try:
        sock = claim_port(config.HOST, config.PORT)
    except OSError as exc:
        running = any(_ora_answers(config.HOST, config.PORT) or time.sleep(1) for _ in range(4))
        if running:
            print(f"  ORA is already running at {url} — opening it.")
            with contextlib.suppress(Exception):
                webbrowser.open(url)
            sys.exit(0)
        print(f"  Port {config.PORT} is taken by another program ({exc}). Close it, or change PORT in ora/config.py.")
        sys.exit(3)
    cfg = uvicorn.Config(app, host=config.HOST, port=config.PORT, log_level="warning",
                         ws_max_size=16 * 1024 * 1024, ws_ping_interval=20, ws_ping_timeout=20,
                         timeout_graceful_shutdown=2)
    _server = uvicorn.Server(cfg)
    winconsole.install_server(request_stop, _stopped)
    _server.run(sockets=[sock])
