"""
A4 O4 headless tests — run with `python tests/test_o4.py`.
The REVIEW-2026-10-09 fix batch (server side). Browser-side fixes: `node tests/test_o4.mjs`.
Each check names the finding number it covers.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_claude as TC                    # noqa: E402  (httpx stub + fake HTTP)
from ora import config, settings            # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


def run(coro):
    return asyncio.run(coro)


# ======================================================================= HIGH
def t03_advisor_work_mode(tmp: Path):
    print("#3 work mode never triggers the advisor")
    from ora import advisor as adv
    settings.PATH = tmp / "settings-o4.json"
    settings._extra.update({"auto_tune": True, "user_overrides": [], "user_presets": {}, "last_autotune": None})

    class L:
        pin = ""
        def __init__(self): self._loaded = ["qwen3.5-9b"]; self.probes = 0
        def model(self): return self.pin or self._loaded[0]
        async def probe(self): self.probes += 1; return {"ok": True, "models": self._loaded, "loaded": self._loaded}
        def client(self): raise RuntimeError("no native api in test")
        async def stream_chat(self, msgs, **kw):
            for _ in range(4):
                await asyncio.sleep(0); yield "w "

    work = types.SimpleNamespace(active=False, busy=False)
    e = types.SimpleNamespace(llm=L(), stt=types.SimpleNamespace(device="cuda"), work=work)
    a = adv.Advisor(e)
    a.resources_sync = lambda: {"cpu": {}, "ram": {}, "gpu": {"ok": True, "name": "RTX 5080", "total_gb": 16,
                                                             "free_gb": 0.5, "used_gb": 15.5}, "ora": {"total_gb": 2.1}}
    a.last_model_id = "qwen3.5-9b"
    before = config.LLM_MAX_TOKENS
    work.active = True; e.llm.pin = "qwen3.6-35b-a3b"
    r = run(a.run(reason="manual"))
    ok(r.get("skipped") == "work mode" and config.LLM_MAX_TOKENS == before, "#3 a run during work mode is skipped (no bench, no survival tier)")
    ok(not settings.PATH.exists() or "max_tokens" not in json.loads(settings.PATH.read_text() or "{}"), "#3 nothing saved to settings.json")

    # the 10-s watch loop: the pinned 35B must not count as "model changed"
    sleeps = {"n": 0}
    real_sleep = asyncio.sleep
    async def fast_sleep(t):
        sleeps["n"] += 1
        if sleeps["n"] > 4:
            raise asyncio.CancelledError
        await real_sleep(0)
    calls = []
    async def fake_run(**kw):
        calls.append(kw); return {"applied": None}
    a.run = fake_run
    adv.asyncio.sleep = fast_sleep
    try:
        run(a.watch())
    finally:
        adv.asyncio.sleep = real_sleep
    ok(calls == [] and a.last_model_id == "qwen3.5-9b", "#3 watch loop ignores the pinned work model (no re-tune)")
    work.busy = True; work.active = False; e.llm.pin = ""; e.llm._loaded = []   # switching back: nothing loaded yet
    sleeps["n"] = 0; adv.asyncio.sleep = fast_sleep
    try:
        run(a.watch())
    finally:
        adv.asyncio.sleep = real_sleep
    ok(calls == [], "#3 …nor while switching back")
    work.busy = False; e.llm._loaded = ["qwen3.5-9b"]
    sleeps["n"] = 0; adv.asyncio.sleep = fast_sleep
    try:
        run(a.watch())
    finally:
        adv.asyncio.sleep = real_sleep
    ok(calls == [], "#3 back in voice mode on the same 9B → no re-tune")
    e.llm._loaded = ["llama-3.1-8b"]
    sleeps["n"] = 0; adv.asyncio.sleep = fast_sleep
    try:
        run(a.watch())
    finally:
        adv.asyncio.sleep = real_sleep
    ok(len(calls) >= 1 and calls[0].get("reason") == "model changed", "#3 a real model change in voice mode still re-tunes")


def t04_episodes():
    print("#4 episodes: 2000 tokens, schema, cut-off retry")
    from ora import episodes as E, llm as L
    ok(config.EPISODE_MAX_TOKENS >= 2000, f"#4 EPISODE_MAX_TOKENS {config.EPISODE_MAX_TOKENS}")
    said = [{"id": i + 1, "user": f"I restore cars number {i}", "assistant": "Nice."} for i in range(4)]
    full = json.dumps({"title": "Cars", "summary": "Grant talked cars.", "topics": [], "decisions": [], "open_threads": [],
                       "learned": [{"section": "Hobbies & projects", "fact": f"Restores cars {i}", "turn": 1} for i in range(12)]})

    class Scripted:
        """stream_chat that ends each reply with a finish_reason, like LmStudio."""
        def __init__(self, *replies): self.replies = list(replies); self.calls = []
        async def stream_chat(self, msgs, **k):
            self.calls.append({"msgs": msgs, **k})
            text, why = self.replies.pop(0)
            if isinstance(text, BaseException):
                raise text
            for i in range(0, len(text), 40):
                yield text[i:i + 40]; await asyncio.sleep(0)
            if k.get("meta") is not None:
                k["meta"]["finish_reason"] = why

    E._SCHEMA["off"] = False
    st = Scripted((full[:300], "length"), (full, "stop"))
    data = run(E.summarize(st, said))
    ok(data.get("title") == "Cars", "#4 a cut-off reply is retried and the second one parses")
    c1, c2 = st.calls
    ok(c1["max_tokens"] == config.EPISODE_MAX_TOKENS and c1["response_format"]["type"] == "json_schema",
       "#4 first ask: full budget + LM Studio json_schema")
    ok(c2["temperature"] == 0.2 and c2["msgs"][-1]["content"] == E.SHORTER and len(c2["msgs"]) == 3,
       "#4 retry after finish_reason=length asks for a SHORTER object at temp 0.2 (no temp-0 truncation loop)")
    sch = c1["response_format"]["json_schema"]["schema"]["properties"]["learned"]
    ok(sch["maxItems"] == config.EPISODE_LEARNED_MAX == 8, "#4 schema caps learned at 8")
    ok("At most 8 learned lines" in c1["msgs"][0]["content"], "#4 prompt caps learned at 8")
    ok(len(E.learned(data, said)) <= 8, "#4 learned() keeps at most 8 even if the model sends 12")

    st = Scripted((full[:300], "length"), (full[:300], "length"))
    try:
        run(E.summarize(st, said)); ok(False, "#4 twice cut off raises")
    except E.EpisodeError as exc:
        ok("cut off at" in str(exc), f"#4 twice cut off → clear error ({exc})")

    E._SCHEMA["off"] = False
    st = Scripted((RuntimeError("LM Studio 400: response_format not supported"), ""), (full, "stop"))
    data = run(E.summarize(st, said))
    ok(data.get("title") == "Cars" and "response_format" not in st.calls[1] and E._SCHEMA["off"],
       "#4 LM Studio refusing the schema → plain JSON, remembered for the run")
    E._SCHEMA["off"] = False

    # LmStudio passes response_format and reports finish_reason
    chunk = lambda d, f=None: "data: " + json.dumps({"choices": [{"delta": d, "finish_reason": f}]})
    http = TC.FakeHTTP(TC.FakeResp(lines=[chunk({"content": '{"a":'}), chunk({"content": "1"}, "length")]))
    lm = L.LmStudio(); lm._client = http; lm.model = lambda: "qwen3.5-9b"
    meta = {}
    out = run(_collect(lm.stream_chat([{"role": "user", "content": "x"}], max_tokens=5,
                                      response_format={"type": "json_schema"}, meta=meta)))
    ok(out == '{"a":1' and meta.get("finish_reason") == "length", "#4 LmStudio stream reports finish_reason=length")
    ok(http.calls[0]["json"]["response_format"] == {"type": "json_schema"}, "#4 response_format reaches LM Studio")


# ===================================================================== MEDIUM
def t05_watchdog(tmp: Path):
    print("#5 watchdog: private bytes, quiet while painting / work mode")
    from ora import watchdog as W
    class MI:  # Windows psutil: rss = working set, private = commit
        rss, private = 42 * W.MB, 900 * W.MB
    class P:
        def __init__(self, pid): pass
        def oneshot(self):
            class C:
                def __enter__(s): return s
                def __exit__(s, *a): return False
            return C()
        def memory_info(self): return MI()
        def num_handles(self): return 10
        def num_threads(self): return 3
    real = sys.modules.get("psutil")
    sys.modules["psutil"] = types.SimpleNamespace(Process=P)
    try:
        st = W._proc_stats(123)
    finally:
        if real is not None:
            sys.modules["psutil"] = real
        else:
            sys.modules.pop("psutil", None)
    ok(st["rss"] == 900 * W.MB, "#5 memory = private bytes, not the trimmable working set")

    studio = types.SimpleNamespace(b=True)
    studio.busy = lambda: studio.b
    e = types.SimpleNamespace(tts=None, health=None, sessions={}, studio=studio,
                              work=types.SimpleNamespace(active=False, busy=False))
    w = W.Watchdog(e)
    seq = iter(range(1000))
    def fake_sample():
        i = next(seq)
        return {"ts": time.time() + i * 60, "server_rss": (100 + 60 * i) * W.MB, "server_handles": 500,
                "server_threads": 40, "worker_pid": None, "worker_rss": None, "worker_handles": None,
                "worker_threads": None, "worker_vram": None, "gpu_free_gb": 6.0}
    w.sample = fake_sample
    for _ in range(config.WATCHDOG_TREND_SAMPLES + 2):
        run(w.tick())
    ok(w.findings == [] and w.quiet_reason() == "painting", "#5 no leak findings while the studio paints")
    studio.b = False
    run(w.tick())
    ok(len(w.samples) == 1 and w.findings == [], "#5 after the painting the trend window restarts (refill isn't a leak)")


def t06_restart_aborts(tmp: Path):
    print("#6 restart_tts aborts running turns first")
    from ora import app as A
    order = []
    class S:
        id = "s1"
        def __init__(self): self.turn = object()
        async def abort_turn(self, why): order.append(("abort", why)); self.turn = None
        async def notice(self, *a, **k): order.append(("notice",))
        async def send_json(self, m): pass
    class T:
        load_error = ""
        def start(self): order.append(("start",))
        async def wait_ready(self): return False
    eng = A.Engines.__new__(A.Engines)
    eng.sessions = {"s1": S()}; eng.tts = T()
    run(eng.restart_tts())
    ok(order[:2] == [("abort", "voice restart"), ("start",)], f"#6 turn aborted before the worker restarts: {order[:2]}")


def t07_turn_race(tmp: Path):
    print("#7 two start_turn calls racing → one live turn")
    import test_escalate as TE
    from ora import session as S, keystore as K
    config.MEMORY_DIR = str(tmp / "mem7"); config.HIBERNATE_MINUTES = 0
    K.use_store(K.MemoryStore())

    async def go():
        e = TE.Engines()
        e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), TE.FakeStt(), TE.ScriptLlm(), TE.FakeHealth(), {}, None
        e.speaker = None
        e.tts = types.SimpleNamespace(cancel=lambda t: None, alive=lambda: True)
        ws = TE.FakeWS()
        real_send = ws.send_text
        async def slow_send(x):            # the await inside abort_turn that opened the race
            await asyncio.sleep(0.01); await real_send(x)
        ws.send_text = slow_send
        s = S.Session(ws, e, "t7"); s.history = []; s._seed_rows = []
        async def forever(turn, *a):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                pass
        s._run_turn = forever
        await s.start_turn(text="one")
        first = s.turn
        await asyncio.gather(s.start_turn(text="two"), s.start_turn(text="three"))
        await asyncio.sleep(0.05)
        live = [t for t in (first,) if not t.cancelled]
        tasks = [t for t in asyncio.all_tasks() if t.get_name().startswith("ora-turn-") and not t.done()]
        ok(first.cancelled and len(tasks) == 1 and tasks[0] is s.turn.task, f"#7 exactly one turn task alive ({len(tasks)})")
        # a stale turn's own error path must not cancel the newer turn
        cur = s.turn
        await s.abort_turn("watchdog", first)
        ok(s.turn is cur and not cur.cancelled, "#7 abort_turn(reason, old_turn) leaves the newer turn running")
        await s.abort_turn("stop")
        await s.close()
    asyncio.run(go())


def t08_unpark_oom(tmp: Path):
    print("#8 CUDA OOM while unparking doesn't kill the voice worker")
    from ora.tts import TtsProxy
    config.TTS_ENGINE = "fake"
    os.environ["ORA_FAKE_UNPARK_FAIL"] = "1"
    async def go():
        loop = asyncio.get_running_loop()
        got = []
        p = TtsProxy(loop, lambda m: got.append(m))
        await loop.run_in_executor(None, p.start)
        try:
            ok(await p.wait_ready(30), "worker ready")
            r = await p.park(True, timeout=10)
            ok(r.get("ok"), "parked")
            p.say(1, 0, "First words after a painting.")
            t0 = time.time()
            while time.time() - t0 < 10 and not any(m[0] == "done" and m[1] == 1 for m in got):
                await asyncio.sleep(0.05)
            ok(any(m[0] == "error" and m[1] == 1 and "out of memory" in m[3] for m in got),
               "#8 the failed unpark is reported as a clause error")
            ok(p.alive(), "#8 …and the worker is still alive")
            p.say(2, 0, "Second try.")
            t0 = time.time()
            while time.time() - t0 < 10 and not any(m[0] == "audio" and m[1] == 2 for m in got):
                await asyncio.sleep(0.05)
            ok(any(m[0] == "audio" and m[1] == 2 for m in got), "#8 the next clause unparks and speaks")
        finally:
            await loop.run_in_executor(None, p.stop)
    try:
        asyncio.run(go())
    finally:
        os.environ.pop("ORA_FAKE_UNPARK_FAIL", None)


def t09_vad_own_model(tmp: Path):
    print("#9 each session's VAD thread has its own Silero")
    from ora.vad import VadWorker
    class Stateful:
        made = []
        def __init__(self): self.calls = 0; self.resets = 0; Stateful.made.append(self)
        def load(self): pass
        def reset(self): self.resets += 1
        def prob(self, f): self.calls += 1; return 0.0
        def fork(self): return Stateful()
    shared = Stateful()
    async def go():
        loop = asyncio.get_running_loop()
        ws = [VadWorker(loop, shared, lambda n: None, lambda a: None, None) for _ in range(2)]
        for w in ws:
            w.start()
        frame = (np.zeros(512, np.int16)).tobytes()
        for _ in range(5):
            for w in ws:
                w.feed(frame)
        await asyncio.sleep(0.3)
        for w in ws:
            w.stop()
        return ws
    ws = asyncio.run(go())
    own = [w.vad for w in ws]
    ok(own[0] is not own[1] and shared not in own, "#9 two sessions → two separate models")
    ok(shared.calls == 0 and shared.resets == 0, "#9 the shared boot model is never run or reset by a session")
    ok(all(v.calls == 5 for v in own), "#9 each model saw only its own session's frames")


def t10_forget_during_build(tmp: Path):
    print("#10 a chat deleted during its episode build stays deleted")
    from ora import memdb, episodes as E
    d = tmp / "m10"; conv = d / "conversations"; conv.mkdir(parents=True)
    rows = [{"t": f"09:0{i}:00", "user": f"I restore cars {i}", "assistant": "Nice."} for i in range(4)]
    (conv / "chat-20261005-090000.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    db = memdb.MemDB(d / "ora.db")
    db.import_conversations(conv)
    sid = "chat-20261005-090000"
    learned_calls = []
    class Mem:
        def archive_db(self): return db
        def current_session(self): return "chat-live"
        def learn_lines(self, c, src): learned_calls.append(c); return len(c)
        def update_patterns(self): pass
        def episodes_changed(self): pass
    class LLM:
        pin = ""
        def model(self): return "fake-9b"
        async def stream_chat(self, msgs, **k):
            db.forget_session(sid)                     # Grant deletes the chat mid-build
            yield json.dumps({"title": "Cars", "summary": "Grant restores cars.", "topics": [], "decisions": [],
                              "open_threads": [], "learned": [{"section": "Hobbies & projects", "fact": "Restores cars", "turn": 1}]})
    w = E.EpisodeWorker(LLM(), Mem(), turn_active=lambda: False, idle_for=lambda: 1e9)
    r = asyncio.run(w.build(sid))
    ok(r is None and db.get_episode(sid) is None, "#10 no episode resurrected for the deleted chat")
    ok(learned_calls == [], "#10 nothing learned from it either")
    ok(db.upsert_episode(sid, date="2026-10-05", title="x", summary="y") == -1, "#10 upsert_episode refuses a tombstoned session")


def t11_index_snapshot(tmp: Path):
    print("#11 recall reads the vector index as one consistent pair")
    from ora.embed import VectorIndex
    from ora import recall as R
    class Racy(VectorIndex):
        """Reading .ids lets a concurrent add() run before .mat is read (what the GIL allows)."""
        @property
        def ids(self):
            v = self.__dict__["ids"]
            if self.__dict__.get("race"):
                self.__dict__["race"] = False
                t = threading.Thread(target=self.add, args=([99], np.ones((1, 4), np.float32)))
                t.start(); t.join(0.05)
                self.__dict__["t"] = t
            return v
        @ids.setter
        def ids(self, v): self.__dict__["ids"] = v
    idx = Racy(np.array([1, 2], np.int64), np.eye(2, 4, dtype=np.float32))
    idx.__dict__["race"] = True
    try:
        res = R._cos_for(idx, np.ones(4, np.float32), [1, 2])
        crashed = None
    except Exception as exc:
        res, crashed = {}, exc
    if idx.__dict__.get("t"):
        idx.__dict__["t"].join(2)
    ok(crashed is None and set(res) == {1, 2}, f"#11 a swap during the read can't mismatch ids/mat ({crashed!r})")


def t12_profile_save(tmp: Path):
    print("#12 profile.md save: fsync + retried replace")
    from ora import profile as P
    path = tmp / "profile12.md"
    prof = P.Profile()
    real_replace, real_fsync = os.replace, os.fsync
    n = {"replace": 0, "fsync": 0}
    def flaky(a, b):
        n["replace"] += 1
        if n["replace"] <= 2:
            raise PermissionError(13, "locked by OneDrive")
        return real_replace(a, b)
    def fs(fd):
        n["fsync"] += 1; return real_fsync(fd)
    P.os.replace, P.os.fsync = flaky, fs
    try:
        P.save(path, prof)
        ok(path.exists() and n["replace"] == 3 and n["fsync"] == 1, f"#12 locked twice → saved on the 3rd try, fsynced ({n})")
        n["replace"] = -100
        try:
            P.save(path, prof, retries=2); ok(False, "#12 permanent lock raises")
        except PermissionError:
            ok(True, "#12 a permanent lock still raises (caller handles it)")
    finally:
        P.os.replace, P.os.fsync = real_replace, real_fsync

    import test_escalate as TE
    from ora import session as S, memory as M, keystore as K
    config.MEMORY_DIR = str(tmp / "mem12"); config.HIBERNATE_MINUTES = 0
    K.use_store(K.MemoryStore())
    async def go():
        e = TE.Engines()
        e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), TE.FakeStt(), TE.ScriptLlm(), TE.FakeHealth(), {}, None
        e.speaker = None
        e.tts = types.SimpleNamespace(cancel=lambda t: None, alive=lambda: True, say=lambda *a: True,
                                      cached_line=lambda t: None, parked=False)
        ws = TE.FakeWS()
        s = S.Session(ws, e, "t12"); s.history = []; s._seed_rows = []
        spoken = []
        async def speak(turn, text, *a, **k): spoken.append(text)
        async def finish(turn, **k): pass
        s._speak, s._finish = speak, finish
        real = M.remember
        def boom(c): raise PermissionError(13, "profile.md is locked")
        M.remember = boom
        try:
            await s.handle_text("remember that my truck is a Silverado")
            t = s.turn
            await asyncio.wait_for(t.task, 10)
        finally:
            M.remember = real
        notes = [m for m in ws.json if m["type"] == "notice"]
        ok(any("Couldn't save that to memory" in m.get("text", "") for m in notes) and spoken
           and not any(m.get("level") == "error" for m in notes), "#12 a locked profile.md → a warning + spoken apology, no crashed turn")
        await s.close()
    asyncio.run(go())


# ======================================================================== LOW
def t17_tts_restarts_reset(tmp: Path):
    print("#17 crash counter resets after 10 healthy minutes")
    from ora import app as A
    class T:
        restarts = 3
        def alive(self): return False
    eng = A.Engines.__new__(A.Engines)
    eng.sessions, eng.tts, eng.restart_lock = {}, T(), asyncio.Lock()
    eng.tts.last_crash_at = time.time() - 3 * 86400        # last crash was days ago
    started = []
    async def restart(): started.append(1)
    eng.restart_tts = restart
    real_sleep = A.asyncio.sleep
    async def no_sleep(t): pass
    A.asyncio.sleep = no_sleep
    try:
        asyncio.run(eng._tts_crashed())
        ok(started and eng.tts.restarts == 1, f"#17 4th crash days later → restarted (count {eng.tts.restarts})")
        for _ in range(3):
            asyncio.run(eng._tts_crashed())                  # a real crash loop: back to back
        ok(eng.tts.restarts == 4 and len(started) == 3, f"#17 a crash loop still stops after 3 restarts ({len(started)})")
    finally:
        A.asyncio.sleep = real_sleep


def t18_t3fast_fallback_sticks(tmp: Path):
    print("#18 T3 fast-loop failure falls back for good")
    from ora import t3fast as F
    calls = {"fast": 0, "stock": 0}
    class T3:
        tfmr = speech_head = object()
        def inference_turbo(self, *a, **k): calls["stock"] += 1; return "stock"
    def broken_fast(self, *a, **k):
        calls["fast"] += 1; raise RuntimeError("shape mismatch")
    real = F.fast_inference_turbo
    F.fast_inference_turbo = broken_fast
    try:
        t3 = T3()
        F.install_safe(t3, log=lambda *a: None)
        def timed_render():                                  # what tts_worker does for clause 0
            fn = t3.inference_turbo
            def inner(*a, **k): return fn(*a, **k)
            had_own = "inference_turbo" in t3.__dict__
            t3.inference_turbo = inner
            try:
                return t3.inference_turbo()
            finally:
                if had_own:
                    t3.inference_turbo = fn
        r = [timed_render() for _ in range(3)]
    finally:
        F.fast_inference_turbo = real
    ok(r == ["stock"] * 3 and calls["fast"] == 1, f"#18 fast loop tried once, stock after ({calls})")


def t19_reader_survives(tmp: Path):
    print("#19 one bad worker event doesn't kill the TTS reader")
    from ora.tts import TtsProxy
    class Conn:
        def __init__(self, msgs): self.msgs = list(msgs)
        def recv(self):
            if not self.msgs:
                raise EOFError
            return self.msgs.pop(0)
    async def go():
        p = TtsProxy(asyncio.get_running_loop(), lambda m: None)
        p.shutting_down = True
        seen = []
        real = p._handle
        def handle(msg):
            seen.append(msg[0])
            if msg[0] == "boom":
                raise KeyError("bad payload")
            real(msg)
        p._handle = handle
        p._read_loop(Conn([("boom",), ("log", "info", "still reading")]), None)
        return seen
    seen = asyncio.run(go())
    ok(seen == ["boom", "log"], f"#19 the reader kept going after an exception ({seen})")


def t20_park_refcount(tmp: Path):
    print("#20 park is reference-counted (paint + work mode overlap)")
    from ora.tts import TtsProxy
    async def go():
        p = TtsProxy(asyncio.get_running_loop(), lambda m: None)
        sent = []
        def send(msg):
            sent.append(msg[0])
            asyncio.get_running_loop().call_later(0.01, p._handle, ("parked" if msg[0] == "park" else "unparked", 5.0, 4))
            return True
        p._send = send
        a = await p.park(True, owner="paint")
        b = await p.park(True, owner="work")
        c = await p.park(False, owner="paint")              # the painting finishes first
        mid = (list(sent), p.parked)
        d = await p.park(False, owner="work")
        return a, b, c, d, mid, sent, p.parked
    a, b, c, d, mid, sent, parked = asyncio.run(go())
    ok(a["ok"] and b.get("shared") and mid == (["park"], True), f"#20 second owner shares the park; first unpark keeps it parked ({mid})")
    ok(c.get("kept") == ["work"] and d["ok"] and sent == ["park", "unpark"] and not parked, f"#20 voice returns only when the last owner is done ({sent})")


def t21_speaker_device(tmp: Path):
    print("#21 speechbrain gets a full CUDA device string")
    src = (ROOT / "ora" / "speaker.py").read_text(encoding="utf-8")
    ok('"cuda:0" if (config.SPEAKER_DEVICE' in src and 'self.device = "cuda" if' not in src, "#21 'cuda:0', not 'cuda'")


def t22_no_blocking(tmp: Path):
    print("#22 no Credential Manager read per turn, no fsync on the loop")
    from ora import keystore as K, escalate, spend
    class Counting(K.MemoryStore):
        n = 0
        def get(self, name): Counting.n += 1; return super().get(name)
    K.use_store(Counting())
    K.set_api_key("sk-ant-api03-" + "x" * 40)
    Counting.n = 0
    for _ in range(50):
        escalate.key_saved()
    ok(Counting.n <= 1, f"#22 50 turns → {Counting.n} Credential Manager read(s)")
    K.clear_api_key()
    ok(escalate.key_saved() is False, "#22 clearing the key is seen at once")
    K.use_store(K.MemoryStore())
    import threading as _th
    main = _th.get_ident()
    where = []
    real = spend.os.fsync
    spend.os.fsync = lambda fd: (where.append(_th.get_ident()), real(fd))[1]
    try:
        L = spend.Ledger(path=tmp / "spend22.jsonl")
        L.record(model="claude-opus-5-5", usage=spend.Usage(output_tokens=10), purpose="t", ms=1, ok=True)
        rows = (tmp / "spend22.jsonl").read_text().splitlines()
        t0 = time.time()
        while not where and time.time() - t0 < 3:
            time.sleep(0.01)
    finally:
        spend.os.fsync = real
    ok(len(rows) == 1 and where and main not in where, "#22 ledger row readable at once; fsync ran on a worker thread")
    from ora import settings as S
    S.PATH = tmp / "settings22.json"
    S.save(); m1 = S.PATH.stat().st_mtime_ns
    time.sleep(0.02); S.save()
    ok(S.PATH.stat().st_mtime_ns == m1, "#22 settings.save() skips the disk when nothing changed")


def t23_llm_reset_and_boot_wait(tmp: Path):
    print("#23 LM Studio URL change doesn't kill a streaming reply")
    from ora import llm as L
    chunk = lambda d, f=None: "data: " + json.dumps({"choices": [{"delta": d, "finish_reason": f}]})
    http = TC.FakeHTTP(TC.FakeResp(lines=[chunk({"content": "one "}), chunk({"content": "two"}, "stop")], delay=0.05))
    closed = []
    async def aclose(): closed.append(1)
    http.aclose = aclose
    lm = L.LmStudio(); lm._client = http; lm.model = lambda: "qwen3.5-9b"
    async def go():
        out = []
        async for ev in lm.stream_events([{"role": "user", "content": "x"}]):
            if not out:
                lm.reset_client()                            # Tune › Brain › URL changed mid-reply
                await asyncio.sleep(0.05)
                mid = list(closed)
            out.append(ev)
        await asyncio.sleep(0.6)
        return out, mid
    out, mid = asyncio.run(go())
    ok([e[1] for e in out if e[0] == "text"] == ["one ", "two"] and mid == [], "#23 the reply finishes on the old client")
    ok(closed == [1] and lm._client is None, "#23 the old client is closed after its stream ends; new requests get a new one")

    from ora import app as A
    class WS:
        def __init__(self): self.sent, self.closed = [], False
        async def accept(self): pass
        async def send_text(self, t): self.sent.append(json.loads(t))
        async def close(self): self.closed = True
    eng = A.engines
    saved = (eng.ready, getattr(eng, "health", None))
    eng.ready = False
    eng.health = types.SimpleNamespace(stage="failed", error="Startup failed: no GPU")
    ws = WS()
    try:
        asyncio.run(asyncio.wait_for(A.ws_endpoint(ws), 5))
        ended = True
    except asyncio.TimeoutError:
        ended = False
    finally:
        eng.ready, eng.health = saved
    ok(ended and ws.closed and any(m.get("level") == "error" and "no GPU" in m.get("text", "") for m in ws.sent),
       "#23 a failed boot ends the waiting socket with the error")


def t24_paint_after_reload(tmp: Path):
    print("#24 a painting finished after a tab reload reaches the new tab")
    from ora import session as S
    from ora import imagegen as G
    old = S.Session.__new__(S.Session); new = S.Session.__new__(S.Session)
    old.closed, new.closed = True, False
    old.id, new.id = "old", "new"
    got = []
    new.history = []
    async def after(res, intent, reply): got.append((res["id"], reply["content"]))
    new._after_paint = after
    eng = types.SimpleNamespace(sessions={"new": new})
    old.e = new.e = eng
    intent = types.SimpleNamespace(kind="t2i", what="a red fox", weak=False)
    asyncio.run(S.Session._after_paint(old, {"ok": True, "id": "img-1"}, intent, {"content": "Painting now."}))
    ok(got and got[0][0] == "img-1" and new.history, f"#24 handed to the open tab ({got})")


def t25_fts_query(tmp: Path):
    print("#25 keyword search keeps apostrophes/accents the way FTS5 indexes them")
    from ora import memdb
    q = memdb.fts_query
    ok(q("what did I say about O'Brien's party") == '"brien" OR "party"', f"#25 O'Brien's → brien ({q(chr(79) + chr(39) + 'Brien' + chr(39) + 's')})")
    ok(q("José and Zoë") == '"josé" OR "zoë"', "#25 accents kept")
    d = tmp / "m25"; conv = d / "conversations"; conv.mkdir(parents=True)
    (conv / "chat-20261003-100000.jsonl").write_text(json.dumps(
        {"t": "10:00:00", "user": "Dinner at O'Brien's with José on Friday", "assistant": "Sounds fun."}) + "\n", encoding="utf-8")
    db = memdb.MemDB(d / "ora.db"); db.import_conversations(conv)
    hits = db.search_turns("O'Brien's", 5)
    ok(bool(hits), f"#25 the archived exchange is found by \"O'Brien's\" ({len(hits)} hit(s))")
    ok(bool(db.search_turns("Jose", 5)), "#25 …and by Jose without the accent")


def t26_episode_failures(tmp: Path):
    print("#26 a session that keeps failing stops blocking the queue")
    from ora import episodes as E
    order = []
    class DB:
        def sessions_needing_episode(self, exclude=(), limit=1000):
            return [{"id": "bad"}, {"id": "good"}] if "good" not in order else [{"id": "bad"}]
        def session_info(self, sid): return {"turns": 0}
    class Mem:
        def archive_db(self): return DB()
        def current_session(self): return "live"
        def update_patterns(self): pass
    w = E.EpisodeWorker(types.SimpleNamespace(pin=""), Mem(), turn_active=lambda: False, idle_for=lambda: 1e9)
    async def build(sid, live=False):
        order.append(sid)
        if sid == "bad":
            raise KeyError("summary")                         # a data problem, not LM Studio
        if len(order) > 6:
            w.stopping = True
        return 1
    w.build = build
    naps = []
    async def nap(s):
        naps.append(s)
        if len(naps) > 8:
            w.stopping = True
    w._nap = nap
    async def go():
        w.loop = asyncio.get_running_loop()
        await asyncio.wait_for(w._run(), 5)
    try:
        asyncio.run(go())
    except Exception as exc:
        print("   ", exc)
    ok(order[:3] == ["bad", "bad", "good"] and 60.0 not in naps, f"#26 two strikes, then the next session ({order[:4]}, naps {naps[:4]})")
    ok(E._unreachable(ConnectionError()) and E._unreachable(RuntimeError("LM Studio 400: no model loaded"))
       and not E._unreachable(KeyError("x")), "#26 LM Studio down = global back-off, data error = per-session strike")


def t27_comfy_log(tmp: Path):
    print("#27 ComfyUI log handle + rotation; URL change stops the old instance")
    from ora import comfy as C, studio as St
    logs = tmp / "root27" / "logs"; logs.mkdir(parents=True)
    (logs / "comfy.log").write_bytes(b"x" * (C.COMFY_LOG_MAX + 1))
    real_root = config.ROOT
    config.ROOT = tmp / "root27"
    real_cmd, real_popen = C.launch_command, C.subprocess.Popen
    py = tmp / "python.exe"; py.write_text("")
    C.launch_command = lambda port: ([str(py), "main.py"], tmp)
    class P:
        pid = 1
        def __init__(self, *a, **k): pass
        def poll(self): return None
    C.subprocess.Popen = P
    try:
        c = C.ComfyClient("http://127.0.0.1:8188")
        c.launch(); first = c._logf
        c.launch()
        ok(first.closed and not c._logf.closed, "#27 relaunch closes the previous log handle")
        ok((logs / "comfy.log.1").exists() and (logs / "comfy.log").stat().st_size < C.COMFY_LOG_MAX,
           "#27 comfy.log rotated past 10 MB")
        c._logf.close()
    finally:
        C.launch_command, C.subprocess.Popen = real_cmd, real_popen
        config.ROOT = real_root
    stopped = []
    class Old:
        url = "http://127.0.0.1:8188"
        def stop_if_ours(self): stopped.append("stop")
        async def aclose(self): stopped.append("close")
    st = St.Studio.__new__(St.Studio)
    st.comfy = Old()
    real_url = config.COMFY_URL
    config.COMFY_URL = "http://127.0.0.1:8189"
    async def go():
        st._client(); await asyncio.sleep(0.1)
    try:
        asyncio.run(go())
    finally:
        config.COMFY_URL = real_url
    ok(stopped == ["stop", "close"], f"#27 URL change stops the ComfyUI ORA launched ({stopped})")


def t28_backfill_dry_run(tmp: Path):
    print("#28 memory_backfill --db dry run leaves the real profile alone")
    sys.path.insert(0, str(ROOT / "tools"))
    import memory_backfill as MB
    mem = tmp / "real28"; mem.mkdir()
    (mem / "profile.md").write_text("# Profile\n", encoding="utf-8")
    box = MB.sandbox(mem, tmp / "dry" / "t.db")
    ok(box != mem and (box / "profile.md").exists() and box.parent == tmp / "dry", "#28 a copy beside the test db")
    src = (ROOT / "tools" / "memory_backfill.py").read_text(encoding="utf-8")
    ok("run_episodes(db, sandbox(mem, db_path) if a.db else mem, a.limit)" in src, "#28 --episodes uses it when --db is given")


def t30_proactor_noise(tmp: Path):
    print("#30 Windows proactor reset noise filtered")
    from ora import app as A
    noise = {"message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)",
             "exception": ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")}
    ok(A.is_proactor_reset_noise(noise), "#30 10054 from _call_connection_lost is dropped")
    ok(not A.is_proactor_reset_noise({"message": "Task exception was never retrieved", "exception": ConnectionResetError()}),
       "#30 other resets still reach the log")
    ok(not A.is_proactor_reset_noise({"message": "_call_connection_lost", "exception": ValueError()}), "#30 other errors untouched")


async def _collect(agen):
    s = ""
    async for d in agen:
        s += d
    return s


# ====================================================================== main
def main():
    tmp = Path(tempfile.mkdtemp(prefix="ora-o4-"))
    for name, fn in sorted(globals().items()):
        if name.startswith("t") and name[1:3].isdigit() and callable(fn):
            try:
                fn(tmp) if fn.__code__.co_argcount else fn()
            except Exception as exc:
                import traceback; traceback.print_exc()
                ok(False, f"{name} crashed: {exc!r}")
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
