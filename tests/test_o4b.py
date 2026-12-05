"""
A4 O4 (rest): dead code, session/memory splits, log volume.

    python tests/test_o4b.py
"""
from __future__ import annotations

import ast
import asyncio
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from ora import config  # noqa: E402

FAILS = 0
N = 0


def ok(cond, msg):
    global FAILS, N
    N += 1
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS += 1


# ----------------------------------------------------------------- splits ---
def t_session_split():
    print("session split")
    from ora import session as S
    from ora.sess import base, claude_turns, interview_flow, memory_turns, paint, voice_gate, work  # noqa: F401
    names = [c.__name__ for c in S.Session.__mro__]
    ok(names[:7] == ["Session", "VoiceGateMixin", "InterviewMixin", "MemoryTurnsMixin", "WorkMixin",
                     "ClaudeTurnsMixin", "PaintMixin"], f"Session composes the six mixins ({names[1:7]})")
    want = {"_gate_then_turn", "_verify_barge", "enroll_start", "_is_echo", "_heard_over_ora", "start_interview",
            "pause_interview", "interview_due", "_memory_intent", "_drop_history", "_recall_note", "_enter_work",
            "_leave_work", "_work_turn", "set_work", "working", "_claude_turn", "_claude_fallback", "_paint_turn",
            "_after_paint", "painting", "_turn_body", "_finish", "on_tts_event", "greet", "_audio_start"}
    missing = [m for m in want if not callable(getattr(S.Session, m, None))]
    ok(not missing, f"every method reachable on Session (missing: {missing})")
    ok(S.Turn is base.Turn and S._CANCEL is base._CANCEL, "ora.session still exports Turn and _CANCEL")
    lg = {m.__name__: m.log.name for m in (voice_gate, interview_flow, memory_turns, work, claude_turns, paint)}
    ok(set(lg.values()) == {"ora.session"}, "mixins log as ora.session (log lines unchanged)")
    src = (ROOT / "ora/session.py").read_text(encoding="utf-8")
    ok(src.count('"type": "audio_start"') == 1, "audio_start sent from one helper (was 3 copies)")
    ok(len(src.splitlines()) < 1000, f"session.py {len(src.splitlines())} lines (was 1695)")


def t_memory_split():
    print("memory split")
    from ora import memlegacy, memory, memtext
    ok(all(hasattr(memtext, n) for n in ("extract", "is_recall", "classify", "confirmation_line", "_echo", "_swap_person")),
       "remember keyword + receipts live in memtext")
    ok(all(hasattr(memlegacy, n) for n in ("overview", "read_chat", "delete_entry", "replace_section", "delete_chat")),
       "pre-A10.4 tab ops live in memlegacy")
    ok(not hasattr(memory, "overview") and not hasattr(memory, "extract"), "memory.py no longer carries them")
    ok(memlegacy._archive is memory._archive and memlegacy._lock is memory._lock, "memlegacy shares memory's archive + lock")
    ok(memtext.extract("Remember that my truck is a Tacoma.") == "my truck is a Tacoma", "extract still works")
    ok(memtext.confirmation_line("fact", "my truck is a Tacoma") == "Saved to memory: your truck is a Tacoma.", "receipt still works")
    for f in ("memory.py", "memtext.py", "memlegacy.py"):
        n = len((ROOT / "ora" / f).read_text(encoding="utf-8").splitlines())
        ok(n < 700, f"{f} {n} lines")


def t_dead_code():
    print("dead code")
    from ora import audio, llm, memtab, tts
    gone = [("audio.i16_to_f32", hasattr(audio, "i16_to_f32")), ("memtab._when", hasattr(memtab, "_when")),
            ("memtab._subject", hasattr(memtab, "_subject")), ("config.PLAYBACK_MAX_PREBUFFER_MS", hasattr(config, "PLAYBACK_MAX_PREBUFFER_MS")),
            ("config.PLAYBACK_UNDERRUN_STEP_MS", hasattr(config, "PLAYBACK_UNDERRUN_STEP_MS"))]
    ok(not any(h for _, h in gone), f"unused helpers removed ({[n for n, h in gone if h]})")
    p = tts.TtsProxy.__init__.__code__.co_names
    ok("on_crash" not in p and "warm_ms" not in p, "TtsProxy write-only fields removed (swapping is read since D4 step 3)")
    ok("last_probe_ok" not in llm.LmStudio.__init__.__code__.co_names, "LmStudio.last_probe_ok removed")
    try:
        import pyflakes  # noqa: F401
        r = subprocess.run([sys.executable, "-m", "pyflakes", str(ROOT / "ora"), str(ROOT / "tools")],
                           capture_output=True, text=True)
        ok(r.stdout.strip() == "", "pyflakes clean on ora/ and tools/" + (f": {r.stdout[:300]}" if r.stdout.strip() else ""))
    except ImportError:
        print("  skip pyflakes not installed")


# ---------------------------------------------------------------- logging ---
def t_log_config():
    print("log volume")
    from ora import app, log as logmod
    ok("speechbrain" in logmod._NOISY, "speechbrain chatter held at WARNING")
    ok(not hasattr(logmod, "RUN_DIR"), "dead logs/runs folder no longer created")
    old = config.LLM_TEMPERATURE
    try:
        config.LLM_TEMPERATURE = old + 0.11
        d = config.changed_from_defaults()
        ok(d.get("LLM_TEMPERATURE") == old + 0.11, "changed value listed")
        ok("VAD_FRAME" not in d and "VERSION" not in d, "defaults left out")
    finally:
        config.LLM_TEMPERATURE = old
    ok("LLM_TEMPERATURE" not in config.changed_from_defaults(), "reset value drops out again")
    src = (ROOT / "ora/app.py").read_text(encoding="utf-8")
    ok("resolved config" not in src and "differ from the defaults" in src, "boot logs the diff, not the full config")
    p = "C:\\Users\\grant\\Desktop\\MY AI APPS\\ora-chatterbox\\voices\\vctk-accents\\p241_023.wav"
    ok(app._short(p).endswith("p241_023.wav") and len(app._short(p)) <= 48, f"settings line keeps the file name: {app._short(p)!r}")
    ok(app._short(0.5) == "0.5" and app._short("x" * 60).endswith("…"), "short values unchanged, long text cut")
    ok(config.TTS_DEBUG_CLAUSE0 == 0, "first-word diagnosis off by default (solved 2026-10-07)")
    w = (ROOT / "ora/tts_worker.py").read_text(encoding="utf-8")
    ok('if dbg["left"] <= 0:\n            return' in w, "no clause-0 log line / wav / hear-back while it's off")
    for f, key in (("static/orb/stage.js", "sentKey"), ("static/orb/meter.js", "sentId")):
        s = (ROOT / f).read_text(encoding="utf-8")
        ok(key in s and "300000" in s, f"{f}: perf line on a new style, then every 5 min")


def t_prune():
    print("prune")
    from ora import log as logmod
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        import os
        import time as _t
        for i in range(5):
            f = d / f"pip-2026100{i}.log"
            f.write_text("x")
            os.utime(f, (_t.time() - 100 + i, _t.time() - 100 + i))
        (d / "environment-latest.txt").write_text("x")
        for i in range(3):
            f = d / f"environment-2026100{i}-000000.txt"
            f.write_text("x")
            os.utime(f, (_t.time() - 50 + i, _t.time() - 50 + i))
        logmod._prune(d, "pip-*.log", 3)
        logmod._prune(d, "environment-2*.txt", 2)
        ok(sorted(p.name for p in d.glob("pip-*.log")) == ["pip-20261002.log", "pip-20261003.log", "pip-20261004.log"],
           "pip logs pruned to the newest 3")
        ok((d / "environment-latest.txt").exists() and len(list(d.glob("environment-2*.txt"))) == 2,
           "environment-latest.txt never counted against the keep")


async def t_turn_lines():
    print("per-turn log lines")
    import test_core as C
    from ora.session import Session
    from ora.tts import TtsProxy

    class Cap(logging.Handler):
        def __init__(self):
            super().__init__(logging.DEBUG)
            self.rows = []

        def emit(self, r):
            self.rows.append((r.levelno, r.getMessage()))

    cap = Cap()
    lg = logging.getLogger("ora.session")
    lg.addHandler(cap)
    lg.setLevel(logging.DEBUG)
    with tempfile.TemporaryDirectory() as d:
        config.MEMORY_DIR = str(Path(d) / "mem")
        config.HIBERNATE_MINUTES = 0
        config.TTS_ENGINE = "fake"
        loop = asyncio.get_running_loop()
        e = C.Engines()
        e.vad, e.stt = C.FakeSilero(), C.FakeStt("what is the meaning of life")
        e.llm = C.FakeLlm("The meaning of life is forty-two. Douglas Adams said so, and who am I to argue?")
        e.health, e.sessions = C.FakeHealth(), {}
        e.tts = TtsProxy(loop, lambda m: None)
        await loop.run_in_executor(None, e.tts.start)
        ok(await e.tts.wait_ready(30), "fake voice ready")
        ws = C.FakeWS()
        s = Session(ws, e, "t")
        e.sessions["t"] = s
        e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
        await s.hello()
        await s.set_mic(True)
        await s.start_turn(audio=np.zeros(16000, np.float32))
        await asyncio.wait_for(s.turn.task, 15)
        info = [m for lv, m in cap.rows if lv >= logging.INFO]
        done = [m for m in info if " done: " in m]
        ok(len(done) == 1 and "(clause 0 gen " in done[0], f"done line carries clause-0 gen: {done[:1]}")
        ok(not any("first audio at" in m for m in info), "separate 'first audio at' line gone")
        starts = [m for m in ws.json if m["type"] == "audio_start"]
        ok(len(starts) == 1, "one audio_start per turn")
        await loop.run_in_executor(None, e.tts.stop)
    lg.removeHandler(cap)


if __name__ == "__main__":
    t_session_split()
    t_memory_split()
    t_dead_code()
    t_log_config()
    t_prune()
    asyncio.run(t_turn_lines())
    print(f"\n{N - FAILS} passed, {FAILS} failed")
    sys.exit(1 if FAILS else 0)
