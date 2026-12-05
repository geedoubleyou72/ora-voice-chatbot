"""
A5 D4 step 3 — the server fields behind the panels' loading / error states.
Run with `python tests/test_d4_states.py`.
  Advisor  phase {step, of} pushed after each stage of a pass, None when done   (Advisor › Measuring n / 5)
  TTS      crashes [{at, code}] (last 3), gave_up, swapping, swap_error           (System › Voice engine keeps stopping, Tune › switching)
  Memory   stats pending / summarizable / worker                                  (Memory › Building memory n / m)
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_claude as TC                    # noqa: E402,F401  (httpx stub)

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


def t1_advisor_phase():
    print("Advisor: phase pushed per stage")
    from ora import advisor as A
    adv = A.Advisor.__new__(A.Advisor)
    adv.busy = False; adv.phase = None; adv.listeners = set(); adv.state = {"auto_tune": False}
    adv.resources = {}; adv.model = {}; adv.bench = {}; adv.profile = {}; adv.recs = {}; adv.turns = []
    adv.last_model_id = ""; adv.on_effects = None
    seen = []

    class S:
        async def send_json(self, p):
            seen.append((p["busy"], p["phase"]))
    adv.listeners.add(S())
    adv.work_mode = lambda: False

    async def res(): adv.resources = {"gpu": {"ok": True}}
    async def info(): return {"ok": True, "current": {"id": "llama-3.1-8b"}}
    async def bench(): adv.bench = {"ok": True}
    adv.refresh_resources = res; adv.model_info = info; adv.quick_bench = bench
    adv.compute_profile = lambda: None; adv.recommend = lambda: None
    A.settings.values = lambda: {}
    asyncio.run(adv.run(reason="test"))
    steps = [ph["step"] for busy, ph in seen if busy and ph]
    ok(steps == [1, 2, 3, 4, 5], f"steps pushed in order while busy: {steps}")
    ok(all(ph["of"] == 5 for busy, ph in seen if ph), "every phase says of 5")
    ok(seen[-1] == (False, None), f"final push: not busy, phase None ({seen[-1]})")
    ok(adv.phase is None and adv.busy is False, "state cleared after the pass")
    # a failing stage still clears the phase
    async def boom(): raise RuntimeError("lm studio fell over")
    adv.model_info = boom; seen.clear()
    try:
        asyncio.run(adv.run(reason="test"))
    except RuntimeError:
        pass
    ok(adv.phase is None and seen[-1] == (False, None), "a stage that raises still ends with phase None")


def t2_tts_crash_log():
    print("TTS: crash log + swap fields")
    try:
        from ora import app as A
    except ModuleNotFoundError as exc:
        print(f"  skip (needs {exc.name} — runs on the ORA machine)"); return

    class W:
        restarts = 0
        crashes: list = []
        def alive(self): return False
    eng = A.Engines.__new__(A.Engines)
    eng.sessions, eng.tts, eng.restart_lock = {}, W(), asyncio.Lock()
    eng.tts.last_crash_at = time.time() - 3 * 86400
    async def restart(): pass
    eng.restart_tts = restart
    real = A.asyncio.sleep
    async def no_sleep(t): pass
    A.asyncio.sleep = no_sleep
    try:
        for code in (3221225477, 3221225477, 1, 3221225477):
            asyncio.run(eng._tts_crashed(code))
    finally:
        A.asyncio.sleep = real
    ok(len(eng.tts.crashes) == 3, f"keeps the last 3 crashes ({len(eng.tts.crashes)})")
    ok([c["code"] for c in eng.tts.crashes] == [3221225477, 1, 3221225477], "codes in order, oldest dropped")
    ok(all(len(c["at"]) == 8 and c["at"].count(":") == 2 for c in eng.tts.crashes), "times are HH:MM:SS")
    eng.tts.last_crash_at = time.time() - 700
    A.asyncio.sleep = no_sleep
    try:
        asyncio.run(eng._tts_crashed(9))
    finally:
        A.asyncio.sleep = real
    ok(len(eng.tts.crashes) == 1 and eng.tts.crashes[0]["code"] == 9, "ten healthy minutes clears the log with the counter")
    # on_tts_event passes the exit code through
    got = []
    async def crashed(code=None): got.append(code)
    eng._tts_crashed = crashed
    async def go():
        eng.on_tts_event(("crash", 3221225477)); await real(0)
    asyncio.run(go())
    ok(got == [3221225477], f"on_tts_event('crash', code) hands the code on ({got})")


def t2b_tts_swap_error():
    print("TTS: swap_error / swapping")
    from ora import tts as T
    t = T.TtsProxy.__new__(T.TtsProxy)
    t.engine = "classic"; t.swapping = "turbo"; t.swap_error = None; t.info = {}; t.sr = 24000
    t._send = lambda m: True
    fwd = []; t.on_event = fwd.append; t._post = lambda fn, *a: fn(*a)   # events also go on to the app
    t._handle(("engine_err", "turbo", "CUDA out of memory"))
    ok(t.swapping == "" and t.swap_error and t.swap_error["to"] == "turbo" and "out of memory" in t.swap_error["error"], f"engine_err records swap_error ({t.swap_error})")
    t.set_engine("turbo")
    ok(t.swap_error is None and t.swapping == "turbo", "set_engine clears swap_error and marks swapping")
    t._handle(("engine_ok", "turbo", {"sr": 24000, "load_s": 14.2}))
    ok(t.engine == "turbo" and t.swapping == "", "engine_ok: engine switched, swapping cleared")


def t3_health_payload():
    print("Health: tts carries crashes / gave_up / swapping / swap_error")
    from ora import health as H
    h = H.Health.__new__(H.Health)
    class T:
        engine = "classic"; sr = 24000; voice_path = ""; voice_ok = True; voice_error = ""; restarts = 4; load_error = ""
        crashes = [{"at": "10:24:02", "code": 3221225477}]; swapping = ""; swap_error = {"to": "turbo", "error": "x", "at": "10:31:07"}
        class ready:
            @staticmethod
            def is_set(): return False
        def alive(self): return False
    class S:
        model_name = "base.en"; device = "cuda"; compute = "float16"
    h.tts = T(); h.stt = S(); h.ready = True; h.stage = "ready"; h.error = ""; h.t0 = time.time(); h.boot_s = 13.7
    h.gpu = {}; h.llm_state = {}; h.watchdog = None
    p = H.Health.payload(h)["tts"]
    ok(p["crashes"] == T.crashes and p["gave_up"] is True, "crashes + gave_up (4 restarts, not alive)")
    ok(p["swapping"] == "" and p["swap_error"]["to"] == "turbo", "swapping + swap_error")
    T.alive = lambda self: True
    ok(H.Health.payload(h)["tts"]["gave_up"] is False, "gave_up is false once the worker is alive again (manual restart)")


def t4_memory_stats():
    print("Memory: stats pending / summarizable / worker")
    from ora import memdb, memtab, memory, episodes
    tmp = Path(tempfile.mkdtemp())
    db = memdb.MemDB(tmp / "ora.db")
    def sess(sid, n):
        for i in range(n):
            db.add_turn(sid, f"{i}", f"u{i}", f"a{i}", ts=f"{sid[5:9]}-{sid[9:11]}-{sid[11:13]}T10:00:0{i}")
    sess("chat-20261001-100000", 4); sess("chat-20261002-100000", 3); sess("chat-20261003-100000", 2)
    db.upsert_episode("chat-20261001-100000", date="2026-10-01", title="t", summary="s")
    real_db, real_cur, real_prof = memtab._db, memory.current_session, memory._profile
    memtab._db = lambda: db
    memory.current_session = lambda: "chat-20261003-100000"
    class P:
        def count(self): return 7
    memory._profile = lambda: P()
    real_idx = memory.archive_index
    memory.archive_index = lambda: (None, None)
    try:
        s = memtab.stats()
        ok(s["summarizable"] == 2, f"summarizable excludes the live session ({s.get('summarizable')})")
        ok(s["pending"] == 1, f"pending = past sessions without an episode ({s.get('pending')})")
        ok(s["worker"] is None, "no worker running → worker None")
        w = episodes.EpisodeWorker(None, memory, turn_active=lambda: False, idle_for=lambda: 999.0)
        episodes._worker = w
        st = memtab.stats()["worker"]
        ok(st == {"building": False, "paused": False, "built": 0, "lm_down": False, "server": "LM Studio", "skipped": 0}, f"idle worker status {st}")  # A18 R2: + server
        w.turn_active = lambda: True; w.failed = {"x": 2, "y": 1}; w.down_streak = 1
        st = memtab.stats()["worker"]
        ok(st["paused"] and st["skipped"] == 1 and st["lm_down"], f"paused while talking, skipped + lm_down counted {st}")
    finally:
        memtab._db, memory.current_session, memory._profile, memory.archive_index = real_db, real_cur, real_prof, real_idx
        episodes._worker = None


for fn in (t1_advisor_phase, t2_tts_crash_log, t2b_tts_swap_error, t3_health_payload, t4_memory_stats):
    try:
        fn()
    except Exception as exc:
        import traceback; traceback.print_exc()
        ok(False, f"{fn.__name__} crashed: {exc!r}")
print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
