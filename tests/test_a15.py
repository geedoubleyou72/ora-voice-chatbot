"""
A15 headless tests — run with `python tests/test_a15.py`.

End-of-clause trim (classic: last token's 40 ms cut from the render; Turbo: the
last speech token dropped ahead of its trailing silence, with the lead-silence
fix still in front), the STT shadow comparison (logged, never on the reply
path), settings rows, requirements floor, and the bench tool's wiring.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_escalate as TE                             # noqa: E402  (httpx stub, Session fakes)
from ora import config, settings as S, stt as STT, tts_worker as W  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class T(np.ndarray):
    """numpy stand-in for a 1-D torch tensor (dim(), shape, slicing)."""
    def dim(self):
        return self.ndim

    @property
    def device(self):
        return "cuda"


def t(xs):
    return np.asarray(xs, dtype=np.int64).view(T)


def trim_units():
    print("end-of-clause trim — pure parts")
    SIL = W.S3GEN_SIL_ID
    ok(W.trailing_run(t([5, 6, SIL, SIL, SIL]), SIL) == 3 and W.trailing_run(t([5, 6]), SIL) == 0, "trailing silence run counted")
    cat = lambda parts: np.concatenate(parts).view(T)  # noqa: E731
    out, dropped = W.drop_last_speech_token(t([10, 11, 12, SIL, SIL, SIL]), SIL, cat)
    ok(dropped and list(out) == [10, 11, SIL, SIL, SIL], f"Turbo: last speech token dropped, silence kept: {list(out)}")
    out, dropped = W.drop_last_speech_token(t([10, SIL, SIL, SIL]), SIL, cat)
    ok(not dropped and list(out) == [10, SIL, SIL, SIL], "a one-token clause is left alone")
    ok(W.keep_samples(50) == 49 * 960 and W.keep_samples(1) == 960 and W.keep_samples(0) == 960, "classic: keep (n − 1) × 960 samples, never zero")


def trim_engine():
    print("end-of-clause trim — wired into the worker engine")
    fake_torch = types.ModuleType("torch")
    fake_torch.cat = lambda parts: np.concatenate(parts).view(T)
    fake_torch.full = lambda shape, v, dtype=None, device=None: np.full(shape, v, dtype=np.int64).view(T)
    real = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    const = types.ModuleType("chatterbox.models.s3gen.const"); const.S3GEN_SIL = W.S3GEN_SIL_ID
    for name in ("chatterbox", "chatterbox.models", "chatterbox.models.s3gen"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["chatterbox.models.s3gen.const"] = const
    try:
        for kind in ("classic", "turbo"):
            seen = []

            class S3:
                def inference(self, speech_tokens=None, ref_dict=None, **kw):
                    seen.append(list(speech_tokens))
                    return (np.zeros((1, len(speech_tokens) * 960), np.float32), None)

            class M:
                s3gen = S3()

            logs = []
            e = W.Engine(kind, "cuda", None)
            e.model = M()
            W._log, old_log = (lambda evt, lvl, msg: logs.append(msg)), W._log
            try:
                W._DROP_LAST_TOKEN = True
                e._lead_silence()
                e._tail_trim()
            finally:
                W._log = old_log
            SIL = W.S3GEN_SIL_ID
            if kind == "classic":
                wav, _ = e.model.s3gen.inference(speech_tokens=t(list(range(100, 150))), ref_dict={})
                ok(wav.shape[-1] == 49 * 960 and seen[-1] == list(range(100, 150)), f"classic: 50 tokens rendered, last 40 ms cut ({wav.shape[-1]} samples)")
            else:
                toks = t(list(range(100, 110)) + [SIL, SIL, SIL])
                e.model.s3gen.inference(speech_tokens=toks, ref_dict={})
                lead = [SIL] * int(W._LEAD_SIL_TOKENS)
                ok(seen[-1] == lead + list(range(100, 109)) + [SIL, SIL, SIL],
                   f"turbo: lead silence + speech minus its last token + trailing silence ({len(seen[-1])} tokens)")
            ok(any("end-of-clause" in m for m in logs), f"{kind}: one log line at load")
        e = W.Engine("classic", "cuda", None)

        class M2:
            class s3gen:
                @staticmethod
                def inference(**kw):
                    return "untouched"
        e.model = M2()
        W._DROP_LAST_TOKEN = False
        before = e.model.s3gen.inference
        e._tail_trim()
        ok(e.model.s3gen.inference is before, "Trim end-of-clause noise off → nothing wrapped")
        W._DROP_LAST_TOKEN = True
    finally:
        if real is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = real


def stt_shadow(tmp: Path):
    print("STT shadow comparison")
    from ora import log as logmod
    rows = []
    old_jsonl = logmod.jsonl
    logmod.jsonl = lambda name, rec: rows.append((name, rec))
    try:
        s = STT.Stt()
        s.model_name, s.device, s.compute = "base.en", "cuda", "float16"

        class Seg:
            def __init__(self, text): self.text = text

        class FakeModel:
            def __init__(self, text, delay=0.0): self.text, self.delay = text, delay
            def transcribe(self, audio, **kw):
                time.sleep(self.delay)
                return [Seg(self.text)], None

        loads = []
        s._load_shadow = lambda name: (loads.append(name), setattr(s, "_shadow", FakeModel("What am I holding?")),
                                       setattr(s, "_shadow_name", name), s._shadow)[-1]
        config.STT_SHADOW_MODEL = "off"
        ok(s.shadow_sync(np.zeros(16000, np.float32), "what am I holding", 30.0) is None and not loads, "off → nothing loaded, nothing logged")
        config.STT_SHADOW_MODEL = "distil-small.en"
        r = s.shadow_sync(np.zeros(16000, np.float32), "what am I holding", 30.0)
        ok(r and r["same"] and r["shadow"] == "distil-small.en" and r["main_ms"] == 30 and loads == ["distil-small.en"],
           f"same words (case/punctuation ignored) → same: {r}")
        s._shadow = FakeModel("What in my holding?")
        r = s.shadow_sync(np.zeros(16000, np.float32), "What am I holding?", 31.0)
        ok(r and not r["same"] and rows[-1][0] == "stt_shadow" and rows[-1][1]["shadow_text"] == "What in my holding?", "differs → logged to stt_shadow.jsonl")
        ok(loads == ["distil-small.en"], "shadow model loaded once")
        config.STT_SHADOW_MODEL = "base.en"
        ok(s.shadow_sync(np.zeros(16000, np.float32), "x", 1.0) is None, "same model as the main one → skipped")
        config.STT_SHADOW_MODEL = "distil-small.en"
        s._shadow = FakeModel("slow", delay=0.5)
        t0 = time.perf_counter()
        s.shadow(np.zeros(16000, np.float32), "slow", 20.0)
        ok((time.perf_counter() - t0) < 0.05, "shadow() returns at once (its own thread)")
        time.sleep(0.7)
        ok(rows[-1][1]["shadow_text"] == "slow", "…and finishes in the background")
    finally:
        logmod.jsonl = old_jsonl
        config.STT_SHADOW_MODEL = "off"


async def session_hook(tmp: Path):
    print("session calls the shadow after its own transcript")
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem"); config.HIBERNATE_MINUTES = 0; config.TTS_ENGINE = "fake"
    loop = asyncio.get_running_loop()
    calls = []

    class Stt(TE.FakeStt):
        async def transcribe(self, audio): return "what time is it"
        def shadow(self, audio, text, ms): calls.append((audio.size, text, ms))

    e = TE.Engines()
    e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), Stt(), TE.ScriptLlm(), TE.FakeHealth(), {}, None
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    await e.tts.wait_ready(30)
    s = Session(TE.FakeWS(), e, "t"); s.history = []; s._seed_rows = []
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    e.llm.push(("text", "Half past three."))
    await s.start_turn(audio=np.zeros(16000, np.float32))
    await asyncio.wait_for(s.turn.task, 10)
    ok(len(calls) == 1 and calls[0][1] == "what time is it" and calls[0][0] == 16000, f"shadow handed the same audio + main text: {calls}")
    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


def wiring():
    print("settings, requirements, bench")
    sch = S.SCHEMA
    ok(sch["tts_tail_trim"]["attr"] == "TTS_DROP_LAST_TOKEN" and sch["tts_tail_trim"]["section"] == "voice"
       and sch["tts_tail_trim"].get("effect") == S.E_TTS, "Tune › Voice › Trim end-of-clause noise (restarts the voice)")
    ok(sch["stt_shadow_model"]["section"] == "ears" and "distil-small.en" in sch["stt_shadow_model"]["choices"]
       and "off" in sch["stt_shadow_model"]["choices"], "Tune › Ears › Compare with (test)")
    ok(config.TTS_DROP_LAST_TOKEN is True and config.STT_SHADOW_MODEL == "off", "defaults: trim on, shadow off")
    src = (ROOT / "ora" / "tts.py").read_text(encoding="utf-8")
    ok('"drop_last_token"' in src, "the worker gets the trim setting at spawn")
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    ok("fastapi>=0.143.0" in req, "requirements: fastapi floor 0.143.0")
    bench = (ROOT / "tools" / "tts_bench.py").read_text(encoding="utf-8")
    vend = ROOT / "tools" / "vendor" / "chatterbox_5de7a54"
    ok((vend / "chatterbox" / "tts_turbo.py").exists() and (vend / "LICENSE").exists() and "nano=" in (vend / "chatterbox" / "tts_turbo.py").read_text(encoding="utf-8"),
       "vendored chatterbox @5de7a54 with Nano + MIT licence")
    ok("sys.path.insert(0, str(VENDOR))" in bench and "not the vendored copy" in bench, "bench loads the vendored copy and refuses any other")
    import ast
    ast.parse(bench)
    ok(True, "bench parses")


# ----------------------------------------------------------------- A15.1
def voices_list(tmp: Path):
    print("A15.1 voice picker: wav, mp3, flac, ogg")
    root = tmp / "proj"
    for rel in ("voices/a.wav", "voices/Eleven-Labs/1, Rafe - Deep.mp3", "voices/b/C.MP3", "voices/d.flac",
                "voices/e.ogg", "voices/notes.txt", "voices/f.m4a"):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    old = config.ROOT
    config.ROOT = root
    try:
        names = [v["name"] for v in S.list_voices()]
    finally:
        config.ROOT = old
    ok(names[0].startswith("Built-in") and sorted(names[1:]) == sorted(["a", "Eleven-Labs/1, Rafe - Deep", "b/C", "d", "e"]),
       f"wav/mp3/flac/ogg listed (any case), txt/m4a not: {names}")
    tune = (ROOT / "static" / "js" / "panes" / "tune.js").read_text(encoding="utf-8")
    ok("mp3" in tune and "No wav files" not in tune, "Tune hint names the formats")


async def give_up_unit():
    print("A15.1 work-model load: deadline, said before the rollback")
    import test_workmode as TW
    from ora import workmode
    order = []
    config.WORK_RELOAD_RETRY_S = 0.01
    config.WORK_LOAD_TIMEOUT_S = 90
    seen = {}

    class Llm(TW.FakeLlm):
        async def load(self, model, *, context_length=None, timeout=300.0):
            seen["load_timeout"] = timeout
            self.order.append("load")
            return {"ok": False, "ms": 5.0, "error": "ReadTimeout"}

        async def reload(self, inst, timeout=180.0):
            seen["reload_timeout"] = timeout
            return await super().reload(inst, timeout)

    e = TW.Eng(); e.llm, e.tts = Llm(order), TW.FakeTts(order)
    w = workmode.WorkMode(e)

    async def told(err):
        order.append(f"told:{err}")
    w.on_give_up = told
    r = await w.enter()
    ok(seen.get("load_timeout") == 90.0 and seen.get("reload_timeout") == 60.0, f"load waits 90 s, each reload try 60 s: {seen}")
    i_told = next((i for i, x in enumerate(order) if x.startswith("told:")), -1)
    ok(i_told > order.index("load") and i_told < order.index("unpark"), f"Grant told after the load gives up, before the rollback: {order}")
    ok(order[i_told] == "told:no answer within 90 s" and "no answer within 90 s" in r["error"], f"timeout named plainly: {r['error']}")
    ok(not w.active and not w.busy and "reload:qwen/qwen3.5-9b" in order, "rolled back to voice mode")


async def busy_and_give_up_session(tmp: Path):
    print("A15.1 session: spoken busy line (cached only), spoken give-up")
    import test_workmode as TW
    from ora import workmode
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem2"); config.HIBERNATE_MINUTES = 0; config.TTS_ENGINE = "fake"
    config.A7_ENABLED = False; config.IMAGE_ENABLED = False; config.VISION_ENABLED = False
    loop = asyncio.get_running_loop()
    order = []
    e = TW.Eng()
    e.vad, e.stt, e.health, e.sessions = TW.FakeSilero(), TW.FakeStt(), TW.FakeHealth(), {}
    e.llm = TW.FakeLlm(order)
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    await e.tts.wait_ready(30)
    e.work = workmode.WorkMode(e)
    ws = TW.FakeWS()
    s = Session(ws, e, "t"); e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    await s.hello()
    says = []
    real_say = e.tts.say
    e.tts.say = lambda *a: (says.append(a), real_say(*a))[1]
    cache = {}
    e.tts.cached_line = lambda t: cache.get(t)

    e.work.busy = True
    await s.handle_text("what am I holding up")
    await TW._turn_done(s)
    ok(any(m["type"] == "notice" and "Still switching" in m.get("text", "") for m in ws.json) and not ws.of("reply") and not says,
       "not pre-rendered yet → on-screen note only, the parked voice is never woken")
    cache[config.WORK_BUSY_LINE] = (np.zeros(2400, np.int16).tobytes(), 0.1)
    ws.json.clear()
    await s.handle_text("what am I holding up")
    await TW._turn_done(s)
    ok(ws.of("reply") and ws.of("reply")[-1]["text"] == config.WORK_BUSY_LINE and not says,
       f"pre-rendered → spoken from cache, no render: {[m['text'] for m in ws.of('reply')]}")
    ws.json.clear()
    await s.handle_text("how's it going")
    await TW._turn_done(s)
    ok(not ws.of("reply") and any(m["type"] == "notice" for m in ws.json), "again within 10 s → note only (no nagging)")
    e.work.busy = False

    # the load fails while ORA is quiet → said at once, not after the rollback; no second line after it
    class Slow(TW.FakeLlm):
        async def load(self, model, *, context_length=None, timeout=300.0):
            self.order.append("load")
            await asyncio.sleep(0.3)
            return {"ok": False, "ms": 300.0, "error": "ReadTimeout"}

        async def reload(self, inst, timeout=180.0):
            await asyncio.sleep(0.5)                     # a slow rollback
            return await super().reload(inst, timeout)
    e.llm = Slow(order)
    order.clear(); ws.json.clear()
    await s.handle_text("work mode")
    stamp = {}
    ok(await TW._until(lambda: any(m["type"] == "reply" and m["text"] == config.WORK_GIVE_UP_LINE for m in ws.json), 20),
       "give-up line spoken")
    stamp["said"] = e.work.busy
    ok(stamp["said"], "…while the rollback is still running (not after it)")
    ok(await TW._until(lambda: not e.work.busy and ws.of("work_mode") and ws.of("work_mode")[-1]["phase"] == "failed", 20), "switch ends: failed, voice mode")
    await asyncio.sleep(0.5)
    await TW._turn_done(s)
    ok(not any(m["type"] == "reply" and "staying in voice mode" in m["text"] for m in ws.json), "no second failure line")
    ok(any(m["type"] == "work_mode" and m.get("why") == "gave_up" and m.get("on") is False for m in ws.json), "UI told it gave up")
    app_src = (ROOT / "ora" / "app.py").read_text(encoding="utf-8")
    ok("WORK_BUSY_LINE, config.WORK_GIVE_UP_LINE, config.WORK_LOAD_FAIL_LINE" in app_src, "all three lines pre-rendered at idle")
    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


async def relines_after_voice_change():
    print("A15.1 pre-rendered lines follow a voice change")
    from ora.tts import TtsProxy
    config.TTS_ENGINE = "fake"
    loop = asyncio.get_running_loop()
    tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, tts.start)
    await tts.wait_ready(30)
    try:
        tts.prerender(["Let me look.", "Still switching models, one moment."])
        end = time.time() + 10
        while time.time() < end and not (tts.cached_line("Let me look.") and tts.cached_line("Still switching models, one moment.")):
            await asyncio.sleep(0.05)
        ok(tts.cached_line("Let me look.") is not None, "rendered for the first voice")
        old = config.TTS_EXAGGERATION
        config.TTS_EXAGGERATION = float(old) + 0.1          # the cache key changes like a new voice clip would
        ok(tts.cached_line("Let me look.") is None, "stale after the change (cache key moved)")
        tts._handle(("voice_ok", "voices/Eleven-Labs/2. James.mp3", 3225.0))
        end = time.time() + 10
        while time.time() < end and not (tts.cached_line("Let me look.") and tts.cached_line("Still switching models, one moment.")):
            await asyncio.sleep(0.05)
        ok(tts.cached_line("Let me look.") is not None and tts.cached_line("Still switching models, one moment.") is not None,
           "voice_ok → every line re-rendered in the new voice")
        config.TTS_EXAGGERATION = old
    finally:
        await loop.run_in_executor(None, tts.stop)


def main():
    trim_units()
    trim_engine()
    with tempfile.TemporaryDirectory() as d:
        stt_shadow(Path(d))
        asyncio.run(session_hook(Path(d)))
    wiring()
    with tempfile.TemporaryDirectory() as d:
        voices_list(Path(d))
        asyncio.run(give_up_unit())
        asyncio.run(busy_and_give_up_session(Path(d)))
        asyncio.run(relines_after_voice_change())
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
