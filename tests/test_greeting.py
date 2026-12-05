"""Greeting + warm-up checks (pure logic, no GPU). Run: python tests/test_greeting.py

1. worker: warm with text returns the greeting PCM + key; warm failure never
   poisons load_error
2. worker: voice conditionals are cached on disk and re-used by a new engine
3. proxy: pre-rendered greeting only served while settings still match
4. session: greeting plays pre-rendered (zero gen), ignores echo barge-in and
   echo utterances while playing, falls back to a live render on key mismatch
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import pickle
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("httpx", types.ModuleType("httpx"))   # llm.py import only; never called here

from ora import config, tts, tts_worker  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}")


# ---------------------------------------------------------------- 1. worker warm
def worker_warm():
    print("worker warm-up renders the greeting")
    ctx = mp.get_context("spawn")
    cmd_p, cmd_c = ctx.Pipe(duplex=False)
    evt_p, evt_c = ctx.Pipe(duplex=False)
    with tempfile.TemporaryDirectory() as d:
        pr = ctx.Process(target=tts_worker.main, args=(cmd_p, evt_c, {"engine": "fake", "cache_dir": d}), daemon=True)
        pr.start()
        got = []
        def recv_until(op, timeout=20):
            t0 = time.time()
            while time.time() - t0 < timeout:
                if evt_p.poll(0.1):
                    m = evt_p.recv(); got.append(m)
                    if m[0] == op:
                        return m
            return None
        ok(recv_until("ready") is not None, "fake worker ready")
        key = ("Yo. What up.", "", 0.4, 0.5, "fake")
        cmd_c.send(("warm", "Yo. What up.", {"temperature": 0.5}, key))
        m = recv_until("warm_ok")
        ok(m is not None and m[1] >= 0, "warm_ok returned")
        ok(m is not None and tuple(m[2]) == key, "greeting key echoed")
        ok(m is not None and isinstance(m[3], bytes) and len(m[3]) > 1000, "greeting PCM returned")
        ok(m is not None and m[4] > 0.3, f"greeting audio length {m and m[4]:.2f}s")
        cmd_c.send(("warm",))
        m = recv_until("warm_ok")
        ok(m is not None and m[3] is None, "plain warm returns no PCM")
        ok(not any(x[0] == "error" for x in got), "no error events")
        # warm is deferred behind speech and coalesced (settings slider drags)
        got.clear()
        for i in range(4):
            cmd_c.send(("warm", f"Hi {i}.", {"temperature": 0.5}, (f"Hi {i}.",)))
        cmd_c.send(("say", 7, 0, "A reply that must not wait behind warm renders.", {"temperature": 0.5}))
        m = recv_until("warm_ok", timeout=15)
        ops = [x[0] for x in got]
        ok("audio" in ops and ops.index("audio") < ops.index("warm_ok"), "reply rendered before the deferred warm")
        time.sleep(1.8)
        while evt_p.poll(0.05):
            got.append(evt_p.recv())
        warms = [x for x in got if x[0] == "warm_ok"]
        ok(len(warms) == 1 and tuple(warms[0][2]) == ("Hi 3.",), f"4 warms coalesced to the latest ({len(warms)} ran)")
        cmd_c.send(("quit",)); pr.join(5)


# ---------------------------------------------------------------- 2. conds cache
class FakeConds:
    def __init__(self, v): self.v = v
    def to(self, dev): return self
    def save(self, f): Path(f).write_bytes(pickle.dumps(self.v))
    @classmethod
    def load(cls, f, map_location=None): return cls(pickle.loads(Path(f).read_bytes()))


class FakeModel:
    prepared = 0
    def __init__(self): self.conds = FakeConds("builtin")
    def prepare_conditionals(self, path, **kw):
        FakeModel.prepared += 1
        time.sleep(0.2)
        self.conds = FakeConds(f"voice:{Path(path).name}")


class Evt:
    def __init__(self): self.msgs = []
    def send(self, m): self.msgs.append(m)


def conds_cache():
    print("voice conditionals disk cache")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "grant.wav"; wav.write_bytes(b"RIFF" + b"\x01" * 4000)
        def eng():
            e = tts_worker.Engine("turbo", "cpu", Evt()); e.model = FakeModel(); e.cache_dir = Path(d) / "cache"; return e
        e1 = eng(); ms1 = e1.condition(str(wav), 0.4)
        ok(FakeModel.prepared == 1 and e1.model.conds.v == "voice:grant.wav", "cold: prepared + saved")
        ok(any((Path(d) / "cache" / "voice").glob("turbo-*.pt")), "cache file written")
        e2 = eng(); ms2 = e2.condition(str(wav), 0.4)
        ok(FakeModel.prepared == 1 and e2.model.conds.v == "voice:grant.wav", "warm: loaded from cache, no prepare")
        ok(ms2 < ms1, f"cache load faster ({ms2:.0f} ms vs {ms1:.0f} ms)")
        wav.write_bytes(b"RIFF" + b"\x02" * 4000)              # new recording → new key
        e3 = eng(); e3.condition(str(wav), 0.4)
        ok(FakeModel.prepared == 2, "changed wav re-prepares")
        for f in (Path(d) / "cache" / "voice").glob("*.pt"):
            f.write_bytes(b"garbage")
        e4 = eng(); e4.condition(str(wav), 0.4)
        ok(FakeModel.prepared == 3 and e4.model.conds.v == "voice:grant.wav", "corrupt cache falls back to prepare")


# ---------------------------------------------------------------- 3 + 4. proxy + session
class FakeWS:
    def __init__(self): self.json = []; self.bytes = []


async def proxy_and_session():
    print("proxy greeting cache + session greeting")
    from ora import session as S
    loop = asyncio.get_running_loop()
    events = []
    px = tts.TtsProxy(loop, lambda m: events.append(m))
    config.GREETING_TEXT = "Yo. What up."
    key = px.greeting_key()
    pcm = b"\x10\x00" * 24000
    px._handle(("warm_ok", 900.0, key, pcm, 1.0))
    await asyncio.sleep(0.05)
    ok(px.warmed.is_set(), "warmed event set")
    ok(px.cached_greeting() == (pcm, 1.0), "cached greeting served")
    old = config.TTS_TEMPERATURE; config.TTS_TEMPERATURE = old + 0.1
    ok(px.cached_greeting() is None, "settings change invalidates cache")
    config.TTS_TEMPERATURE = old
    px._handle(("warm_ok", -1.0, None, None, 0.0))
    ok(px.cached_greeting() == (pcm, 1.0), "failed re-warm keeps last good greeting")
    ok(px.load_error == "", "failed warm never sets load_error")

    # session with fakes
    sent_say = []
    px.say = lambda turn, seq, text: sent_say.append((turn, seq, text)) or True
    px.cancel = lambda turn: None
    class Health:
        async def gpu_snapshot(self): return {}
    class Stt:
        async def run(self, fn, *a): return fn(*a) if callable(fn) else {}
    eng = types.SimpleNamespace(tts=px, stt=Stt(), health=None, speaker=None, advisor=None)
    s = S.Session.__new__(S.Session)
    # minimal fields the greeting path touches
    s.e = eng; s.loop = loop; s.turn = None; s.turn_no = 0; s.speaking_until = 0.0; s._greet_until = 0.0
    s._play_t0 = 0.0; s._last_turn_id = 0; s.closed = False; s.enroll = None; s.sleeping = False
    s.mic_on = True; s.history = []; s.last_activity = time.time(); s._barge_pending = False
    out = FakeWS()
    async def send_json(o): out.json.append(o)
    async def send_bytes(b): out.bytes.append(b)
    async def set_state(*a, **k): pass
    s.send_json = send_json; s.send_bytes = send_bytes; s.set_state = set_state
    s._spk = lambda: None
    fired = []
    s._fire = lambda coro: fired.append(coro) or coro.close()

    t0 = time.perf_counter()
    await s.greet()
    await asyncio.sleep(0.05)
    t = s.turn
    ok(any(o.get("type") == "audio_start" for o in out.json), "audio_start sent")
    ok(len(out.bytes) >= 1 and len(out.bytes[0]) > len(pcm), "pre-rendered PCM pushed")
    ok(sent_say == [], "no TTS generation for the greeting")
    ok(s._greet_until > time.time(), "greeting playback window armed")
    ms = (time.perf_counter() - t0) * 1000
    ok(ms < 150, f"greeting dispatched in {ms:.0f} ms")
    # echo during greeting
    s._on_speech_start(10)
    ok(not fired, "echo speech-start ignored during greeting")
    import numpy as np
    s._on_utterance(np.zeros(16000, dtype=np.float32))
    ok(not fired, "echo utterance ignored during greeting")
    # after the window, speech works again
    await asyncio.sleep(0.05)
    s._greet_until = 0.0
    if s.turn is not None and s.turn.greeting:
        s.turn.cancelled = True
    s._on_utterance(np.zeros(16000, dtype=np.float32))
    ok(len(fired) == 1, "speech after greeting starts a turn")

    # mismatch → live render
    fired.clear(); out.json.clear(); out.bytes.clear(); s.turn = None; s._greet_until = 0.0
    config.GREETING_TEXT = "Evening, Grant."
    await s.greet()
    await asyncio.sleep(0.05)
    ok(any(x[2].startswith("Evening") for x in sent_say), "changed greeting renders live")


# ---------------------------------------------------------------- 5. control dispatch
def _stub_fastapi():
    class Any_:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k):
            if len(a) == 1 and callable(a[0]) and not k:
                return a[0]
            return Any_()
        def __getattr__(self, n): return Any_()
    fa = types.ModuleType("fastapi"); fa.FastAPI = Any_; fa.WebSocket = object; fa.Request = object
    class WSD(Exception): pass
    fa.WebSocketDisconnect = WSD
    r = types.ModuleType("fastapi.responses"); r.FileResponse = Any_; r.JSONResponse = Any_
    st = types.ModuleType("fastapi.staticfiles"); st.StaticFiles = Any_
    sys.modules.setdefault("fastapi", fa); sys.modules.setdefault("fastapi.responses", r); sys.modules.setdefault("fastapi.staticfiles", st)


async def control_dispatch():
    print("slow controls never block the socket reader")
    _stub_fastapi()
    try:
        from ora import app as A
    except Exception as exc:
        ok(False, f"import ora.app with stubs: {exc}")
        return
    for t in ("settings", "preset_apply", "advisor_run", "enroll_start", "greet", "watchdog_recycle", "memory_overview"):
        ok(t not in A._INLINE_CONTROLS, f"'{t}' runs off the reader")
    order = []
    async def slow(s, obj):
        order.append(("start", obj["n"])); await asyncio.sleep(0.3); order.append(("end", obj["n"]))
    real = A.handle_control; A.handle_control = slow
    s = types.SimpleNamespace(closed=False)
    t0 = time.perf_counter()
    A._spawn_control(s, {"type": "settings", "n": 1}); A._spawn_control(s, {"type": "settings", "n": 2})
    ms = (time.perf_counter() - t0) * 1000
    ok(ms < 20, f"spawn returns immediately ({ms:.1f} ms)")
    await asyncio.sleep(0.8)
    ok(order == [("start", 1), ("end", 1), ("start", 2), ("end", 2)], "controls stay serialized in arrival order")
    async def boom(s, obj): raise RuntimeError("x")
    notes = []
    async def notice(t, lvl="info"): notes.append((t, lvl))
    A.handle_control = boom
    A._spawn_control(types.SimpleNamespace(closed=False, notice=notice), {"type": "settings"})
    await asyncio.sleep(0.1)
    ok(notes and notes[0][1] == "error", "failed control surfaces a notice, reader survives")
    # re-entrancy: advisor_run holds the queue, then its auto-apply calls _serial → must not deadlock
    async def advisor_like(s, obj):
        await A._serial(asyncio.sleep(0.01)); order.append("inner-done")
    A.handle_control = advisor_like
    order.clear()
    A._spawn_control(types.SimpleNamespace(closed=False), {"type": "advisor_run"})
    await asyncio.sleep(0.3)
    ok(order == ["inner-done"], "advisor auto-apply inside advisor_run doesn't deadlock")
    # greet / enrollment never wait behind a slow settings change
    order.clear()
    async def mixed(s, obj):
        if obj["type"] == "settings":
            await asyncio.sleep(0.5)
        order.append(obj["type"])
    A.handle_control = mixed
    A._spawn_control(types.SimpleNamespace(closed=False), {"type": "settings"})
    A._spawn_control(types.SimpleNamespace(closed=False), {"type": "greet"})
    A._spawn_control(types.SimpleNamespace(closed=False), {"type": "enroll_start"})
    await asyncio.sleep(0.1)
    ok(order == ["greet", "enroll_start"], "greet + enrollment don't queue behind settings")
    await asyncio.sleep(0.6)
    ok(order[-1] == "settings", "settings still completes")
    A.handle_control = real
    # shutdown: worker killed with the console → no respawn
    restarted = []
    eng = A.Engines.__new__(A.Engines)
    eng.restart_lock = asyncio.Lock(); eng.sessions = {}
    eng.tts = types.SimpleNamespace(alive=lambda: True, restarts=0)
    async def rs(): restarted.append(1)
    eng.restart_tts = rs
    await eng._tts_crashed()
    ok(not restarted, "worker already back/alive after grace → no double restart")
    eng.tts = types.SimpleNamespace(alive=lambda: False, restarts=0)
    await eng._tts_crashed()
    ok(restarted == [1], "real crash still restarts")


async def speaker_trust():
    print("voiceprint trust window")
    from ora import session as S
    s = S.Session.__new__(S.Session)
    s._verified_at = 0.0
    config.SPEAKER_TRUST_S = 180; config.SPEAKER_TRUST_RELIEF = 0.15
    near = {"score": 0.245, "bar": 0.33}
    ok(not s._trusted(near, False), "no trust before any verified match")
    s._verified_at = time.time() - 30
    ok(s._trusted(near, False), "near miss 0.245 passes 30 s after a match")
    ok(not s._trusted({"score": 0.10, "bar": 0.33}, False), "stranger-level 0.10 still rejected")
    ok(not s._trusted(near, True), "never while ORA is speaking (echo)")
    s._verified_at = time.time() - 400
    ok(not s._trusted(near, False), "trust expires")
    config.SPEAKER_TRUST_S = 0; s._verified_at = time.time()
    ok(not s._trusted(near, False), "trust window 0 = off")
    config.SPEAKER_TRUST_S = 180


def real_engine_paths():
    print("real-engine code paths (fake model, stub torch)")
    import contextlib
    import numpy as np
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except Exception:
            t = types.ModuleType("torch")
            t.inference_mode = contextlib.nullcontext
            t.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
            sys.modules["torch"] = t
    class Net:
        def __init__(self): self.dev = "cpu"
        def to(self, d): self.dev = d; return self
    class WM:
        def __init__(self): self.perth_net = Net(); self.calls = 0
        def apply_watermark(self, wav, sample_rate): self.calls += 1; return wav
    class Part:
        def inference(self, **k): time.sleep(0.02); return 1
        def inference_turbo(self, **k): time.sleep(0.03); return 1
    class Model:
        def __init__(self): self.t3 = Part(); self.s3gen = Part(); self.watermarker = WM(); self.sr = 24000
        def generate(self, text, **kw):
            self.t3.inference_turbo(); self.s3gen.inference()
            return self.watermarker.apply_watermark(np.zeros(2400, dtype=np.float32), sample_rate=24000)
    evt = Evt()
    e = tts_worker.Engine("turbo", "cuda", evt); e.model = Model(); e.sr = 24000
    e._watermarker_to_device()
    ok(e.model.watermarker.perth_net.dev == "cuda", "watermarker moved to the GPU")
    ok(any("watermarker on cuda" in m[2] for m in evt.msgs if m[0] == "log"), "watermarker warm logged")
    e.generate("hello", {"temperature": 0.5})
    lines = [m[2] for m in evt.msgs if m[0] == "log" and "first render" in m[2]]
    ok(lines and "t3" in lines[0] and "s3gen" in lines[0] and "watermark" in lines[0], f"first-render breakdown: {lines[0] if lines else None}")
    ok("inference_turbo" not in e.model.t3.__dict__ and "apply_watermark" not in e.model.watermarker.__dict__, "timing wrappers removed after first render")
    n = len(evt.msgs); e.generate("again", {"temperature": 0.5})
    ok(len(evt.msgs) == n, "later renders not instrumented")


def engine_hot_swap():
    print("engine hot-swap inside the worker (no downtime)")
    ctx = mp.get_context("spawn")
    cmd_p, cmd_c = ctx.Pipe(duplex=False)
    evt_p, evt_c = ctx.Pipe(duplex=False)
    with tempfile.TemporaryDirectory() as d:
        pr = ctx.Process(target=tts_worker.main, args=(cmd_p, evt_c, {"engine": "fake", "cache_dir": d}), daemon=True)
        pr.start()
        got = []
        def pump(until=None, timeout=10):
            t0 = time.time()
            while time.time() - t0 < timeout:
                if evt_p.poll(0.05):
                    m = evt_p.recv(); got.append((time.time(), m))
                    if until and until(m):
                        return m
            return None
        ok(pump(lambda m: m[0] == "ready") is not None, "worker ready (fake)")
        got.clear()
        t_req = time.time()
        cmd_c.send(("engine", "fake-b"))
        for i in range(3):
            cmd_c.send(("say", 50 + i, 0, "Still talking while the other engine loads.", {"temperature": 0.5}))
        m = pump(lambda m: m[0] == "engine_ok")
        ok(m is not None and m[1] == "fake-b" and m[2]["hot"] is False, f"engine_ok after background load ({m and m[2].get('load_s')}s)")
        t_ok = [t for t, x in got if x[0] == "engine_ok"][0]
        audio_before = [t for t, x in got if x[0] == "audio" and t < t_ok]
        ok(len(audio_before) >= 1, f"{len(audio_before)} replies rendered DURING the load (no downtime)")
        got.clear()
        cmd_c.send(("engine", "fake"))
        m = pump(lambda m: m[0] in ("engine_ok", "engine_err"))
        ok(m is not None and m[0] == "engine_ok" and m[2]["hot"] is True, "switch back is instant (kept hot)")
        cmd_c.send(("say", 60, 0, "After the swap.", {"temperature": 0.5}))
        ok(pump(lambda m: m[0] == "audio" and m[1] == 60) is not None, "speech works after swapping back")
        cmd_c.send(("quit",)); pr.join(5)



# ---------------------------------------------------------------- O1. boot gate + shape warm
def gpu_gate_and_shape_warm():
    print("O1: worker holds the GPU until released; reply-length shape warm after the greeting")
    ctx = mp.get_context("spawn")

    def spawn(init, gate):
        cmd_p, cmd_c = ctx.Pipe(duplex=False)
        evt_p, evt_c = ctx.Pipe(duplex=False)
        pr = ctx.Process(target=tts_worker.main, args=(cmd_p, evt_c, init, gate), daemon=True)
        pr.start()
        return pr, cmd_c, evt_p

    def pump(evt_p, got, until=None, timeout=10.0, text=None):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if evt_p.poll(0.05):
                m = evt_p.recv(); got.append(m)
                if until and m[0] == until:
                    return m
                if text and m[0] == "log" and text in m[2]:
                    return m
        return None

    with tempfile.TemporaryDirectory() as d:
        # 1. gate held → no ready; released → ready, wait logged, shape warm runs after the greeting
        gate = ctx.Event()
        pr, cmd_c, evt_p = spawn({"engine": "fake", "cache_dir": d, "shape_warm": True}, gate)
        got = []
        ok(pump(evt_p, got, "ready", timeout=2.0) is None, "worker waits while the GPU gate is held")
        gate.set()
        ok(pump(evt_p, got, "ready", timeout=10.0) is not None, "worker ready once the gate opens")
        ok(any(m[0] == "log" and "for the server's ears" in m[2] for m in got), "gate wait logged")
        cmd_c.send(("warm", "Yo.", {"temperature": 0.5}, ("Yo.",)))
        ok(pump(evt_p, got, "warm_ok") is not None, "greeting warm ok")
        ok(pump(evt_p, got, text="shape warm-up in", timeout=5.0) is not None, "shape warm runs after the greeting")
        cmd_c.send(("warm",))
        pump(evt_p, got, "warm_ok")
        got.clear(); pump(evt_p, got, timeout=1.0)
        ok(not any(m[0] == "log" and "shape warm-up" in m[2] for m in got), "shape warm runs once, not after later warms")
        cmd_c.send(("quit",)); pr.join(5)

        # 2. a reply that arrives first cancels the shape warm
        pr, cmd_c, evt_p = spawn({"engine": "fake", "cache_dir": d, "shape_warm": True}, None)
        got = []
        pump(evt_p, got, "ready")
        cmd_c.send(("warm", "Yo.", {"temperature": 0.5}, ("Yo.",)))
        cmd_c.send(("say", 1, 0, "First real reply.", {"temperature": 0.5}))
        pump(evt_p, got, "done", timeout=10.0)
        pump(evt_p, got, timeout=1.5)
        ops = [m[0] for m in got]
        ok("warm_ok" in ops and "audio" in ops, "greeting + reply rendered")
        ok(not any(m[0] == "log" and "shape warm-up" in m[2] for m in got), "shape warm skipped when a reply came first")
        cmd_c.send(("quit",)); pr.join(5)

        # 3. gate never opened → worker goes ahead after gpu_gate_s
        gate = ctx.Event()
        pr, cmd_c, evt_p = spawn({"engine": "fake", "cache_dir": d, "gpu_gate_s": 0.5}, gate)
        got = []
        ok(pump(evt_p, got, "ready", timeout=5.0) is not None, "gate timeout: worker still starts")
        ok(any(m[0] == "log" and "gate timed out" in m[2] for m in got), "gate timeout logged as a warning")
        cmd_c.send(("quit",)); pr.join(5)

        # 4. fake engines skip the shape warm by default (keeps other tests' event order)
        pr, cmd_c, evt_p = spawn({"engine": "fake", "cache_dir": d}, None)
        got = []
        pump(evt_p, got, "ready")
        cmd_c.send(("warm", "Yo.", {"temperature": 0.5}, ("Yo.",)))
        pump(evt_p, got, "warm_ok"); pump(evt_p, got, timeout=1.0)
        ok(not any(m[0] == "log" and "shape warm-up" in m[2] for m in got), "no shape warm on fake engines by default")
        cmd_c.send(("quit",)); pr.join(5)

    # 5. TF32 flags (stub torch)
    import types as _t
    saved = sys.modules.get("torch")
    calls = {}
    stub = _t.ModuleType("torch")
    stub.backends = _t.SimpleNamespace(cuda=_t.SimpleNamespace(matmul=_t.SimpleNamespace(allow_tf32=False)),
                                       cudnn=_t.SimpleNamespace(allow_tf32=False))
    stub.set_float32_matmul_precision = lambda v: calls.setdefault("prec", v)
    sys.modules["torch"] = stub
    try:
        ok(tts_worker._cuda_fast_math("cpu") == "", "TF32 untouched on CPU")
        msg = tts_worker._cuda_fast_math("cuda")
        ok(stub.backends.cuda.matmul.allow_tf32 and stub.backends.cudnn.allow_tf32 and calls.get("prec") == "high",
           f"TF32 on + precision high ({msg})")
    finally:
        if saved is not None:
            sys.modules["torch"] = saved
        else:
            sys.modules.pop("torch", None)



async def boot_order():
    print("O1: boot order — ears before the worker's GPU, advisor after ready")
    _stub_fastapi()
    from ora import app as A, config as C
    import logging
    seq = []
    class Rec(logging.Handler):
        def emit(self, r): seq.append(("log", r.getMessage()))
    h = Rec(); logging.getLogger("ora.app").addHandler(h); logging.getLogger("ora.app").setLevel(logging.INFO)

    class Tts:
        load_error = ""; info = {}
        def start(self, hold_gpu=False): seq.append(("tts.start", hold_gpu))
        def release_gpu(self): seq.append(("release_gpu",))
        async def wait_ready(self): seq.append(("tts.ready",)); return True
        def warm(self): seq.append(("tts.warm",))
        async def wait_warm(self, t): return True
    class Stt:
        model_name, device, compute = "base.en", "cpu", "int8"
        def __init__(self, fail=False): self.fail = fail
        async def run(self, fn): return fn()
        def load(self): seq.append(("stt.load",))
        def warmup(self):
            if self.fail: raise RuntimeError("stt broke")
            seq.append(("stt.warm",))
    class Llm:
        async def probe(self): return {"ok": False}
    class Advisor:
        async def run(self, reason):
            await asyncio.sleep(0.05); seq.append(("advisor.run", A.engines.ready)); return {}
        def start(self): seq.append(("advisor.start",))
    def ns(**k): return types.SimpleNamespace(**k)
    saved = {k: getattr(A.engines, k, None) for k in ("tts", "stt", "vad", "llm", "speaker", "health", "advisor", "watchdog", "ready", "boot_t0")}
    saved_warm = C.TTS_WARMUP
    try:
        for fail in (False, True):
            seq.clear()
            A.engines.tts, A.engines.stt, A.engines.llm, A.engines.advisor = Tts(), Stt(fail), Llm(), Advisor()
            A.engines.vad = ns(load=lambda: seq.append(("vad.load",)))
            A.engines.speaker = ns(load_profile=lambda: False)
            A.engines.health = ns(stage="", error="", ready=False, boot_s=0, start=lambda: None)
            A.engines.watchdog = ns(start=lambda: None)
            A.engines.ready = False; A.engines.boot_t0 = time.time()
            C.TTS_WARMUP = True
            await A._boot(asyncio.get_running_loop())
            await asyncio.sleep(0.15)
            ops = [x[0] for x in seq]
            if not fail:
                ok(("tts.start", True) in seq, "worker spawned holding the GPU")
                ok(ops.index("stt.warm") < ops.index("release_gpu") < ops.index("tts.ready"), "GPU released after STT warm, before waiting on the voice")
                rdy = next(i for i, x in enumerate(seq) if x[0] == "log" and x[1].startswith("ready in"))
                ok(ops.index("advisor.run") > rdy and ("advisor.run", True) in seq, "advisor bench runs after ready")
                ok(ops.index("advisor.start") > ops.index("advisor.run"), "advisor watch starts after its boot pass")
                ph = [x[1] for x in seq if x[0] == "log" and x[1].startswith("boot phases")]
                ok(ph and all(k in ph[0] for k in ("spawn", "ears", "voice_load", "voice_warm", "llm_probe")), f"boot phases logged: {ph[0] if ph else None}")
            else:
                ok("release_gpu" in ops, "GPU released even when STT fails")
                ok(A.engines.health.stage == "failed", "STT failure still reported as a failed boot")
    finally:
        for k, v in saved.items():
            setattr(A.engines, k, v)
        C.TTS_WARMUP = saved_warm
        logging.getLogger("ora.app").removeHandler(h)


def main():
    engine_hot_swap()
    real_engine_paths()
    gpu_gate_and_shape_warm()
    worker_warm()
    conds_cache()
    asyncio.run(proxy_and_session())
    asyncio.run(control_dispatch())
    asyncio.run(speaker_trust())
    asyncio.run(boot_order())
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
