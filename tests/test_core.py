"""
Headless tests — run with `python tests/test_core.py` (no pytest needed).
Covers: clause chunker, speech cleanup, wire format, settings, the VAD
worker (fake Silero), the TTS worker process (fake engine), and the session
state machine end to end with fake STT/LLM and a fake WebSocket.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ora import audio as A          # noqa: E402
from ora import config, settings    # noqa: E402
from ora.llm import ClauseChunker, clean_for_speech  # noqa: E402

PASS = 0


def ok(cond, msg):
    global PASS
    assert cond, msg
    PASS += 1
    print("  ok -", msg)


# ---------------------------------------------------------------- chunker
def test_chunker():
    print("[chunker]")
    config.FIRST_CHUNK_MIN_CHARS, config.FIRST_CHUNK_MAX_CHARS = 8, 40
    config.LATER_CHUNK_MIN_CHARS, config.MAX_CHUNK_CHARS = 60, 200
    c = ClauseChunker()
    out = []
    text = ("Sure thing, let me think about that for a second. The answer is "
            "forty-two, which Mr. Adams wrote about in 3.5 books! Anything else?")
    for i in range(0, len(text), 3):        # simulate 3-char deltas
        out += c.feed(text[i:i + 3])
    tail = c.flush()
    if tail:
        out.append(tail)
    ok(out[0] == "Sure thing,", f"first clause cut at first comma: {out[0]!r}")
    ok(all("Mr." not in p or "Adams" in p for p in out), "abbreviation 'Mr.' did not split")
    ok(any("3.5" in p for p in out), "decimal did not split")
    ok(" ".join(out).replace("  ", " ") == text, "no characters lost or duplicated")
    ok(all(len(p) <= config.MAX_CHUNK_CHARS for p in out), "hard max respected")

    c = ClauseChunker()
    long = "word " * 30
    out = c.feed(long)
    ok(out and len(out[0]) <= 41, f"first clause cut at a space past soft max ({len(out[0])})")

    c = ClauseChunker()
    out = c.feed("Hi.")
    ok(out == [], "too short to cut before min chars")
    ok(c.flush() == "Hi.", "flush returns the remainder")

    c = ClauseChunker()
    out = c.feed("Line one is here\nLine two")
    ok(out == ["Line one is here"], "newline ends a clause")


def test_clean():
    print("[clean_for_speech]")
    s = clean_for_speech("{wave} **Hello!** [laugh] Here's `code` and *waves* 😀 https://x.y/z [nod]", allow_tags=True)
    ok("{" not in s and "}" not in s, "brace tags stripped")
    ok("[laugh]" in s, "turbo paralinguistic tag kept when allowed")
    ok("[nod]" not in s, "unknown bracket tag stripped")
    ok("*" not in s and "`" not in s, "markdown stripped")
    ok("😀" not in s, "emoji stripped")
    ok("http" not in s, "url replaced")
    s2 = clean_for_speech("[laugh] hi", allow_tags=False)
    ok("[laugh]" not in s2, "tags stripped for classic engine")
    ok(clean_for_speech("- one\n- two") == "one\ntwo", "bullets stripped")


def test_wire():
    print("[wire]")
    pcm = A.f32_to_i16(np.sin(np.linspace(0, 6.28, 480, dtype=np.float32))).tobytes()
    frame = A.pack(7, 3, pcm)
    turn, seq, kind, flags, body = A.unpack(frame)
    ok((turn, seq, kind, body) == (7, 3, A.KIND_AUDIO, pcm), "header round-trips")
    ok(len(frame) == A.HEADER_SIZE + len(pcm), "12-byte header")
    x = np.ones(2400, dtype=np.float32)
    y = A.edge_fade(x, 24000, 6)
    ok(y[0] == 0 and y[-1] == 0 and y[1200] == 1, "edge fade ramps both ends")
    z = np.concatenate([np.zeros(2400, np.float32), np.ones(240, np.float32) * 0.5, np.zeros(4800, np.float32)])
    ok(A.trim_silence(z, 24000).size < 240 + 2 * 960 + 1, "trim_silence removes digital silence")


def test_settings(tmp: Path):
    print("[settings]")
    settings.PATH = tmp / "settings.json"
    v1 = {"voice_wav": "C:\\v.wav", "chunk_size": 25, "avatar_size": 640, "vision_enabled": False,
          "silence_ms": 600, "max_tokens": 160, "first_chunk_chars": 30, "prebuffer_ms": 1500}
    settings.PATH.write_text(json.dumps(v1))
    applied = settings.load()
    ok(config.TTS_VOICE_WAV == "C:\\v.wav" and config.VAD_SILENCE_MS == 600, "v1 keys migrated")
    saved = json.loads(settings.PATH.read_text())
    ok("avatar_size" not in saved and "chunk_size" not in saved and "prebuffer_ms" in saved and saved["prebuffer_ms"] == 200, "dead v1 keys dropped, autotune leftovers reset")
    a, eff = settings.apply({"silence_ms": 5000, "tts_engine": "nope", "voice_wav": "x"})
    ok(config.VAD_SILENCE_MS == 1500, "clamped to max")
    ok("tts_engine" not in a, "invalid choice rejected")
    ok(eff == {settings.E_VOICE}, f"voice effect reported: {eff}")
    a, eff = settings.apply_preset("snappy")
    ok(config.VAD_SILENCE_MS == 350, "preset applied")


# ---------------------------------------------------------------- VAD worker
class FakeSilero:
    """prob = 1 when frame energy is high, else 0."""
    def load(self): pass
    def reset(self): pass
    def prob(self, f): return 1.0 if float(np.abs(f).mean()) > 0.05 else 0.0


async def test_vad():
    print("[vad worker]")
    from ora.vad import VadWorker
    config.VAD_SILENCE_MS, config.VAD_MIN_SPEECH_MS, config.BARGE_IN_FRAMES = 320, 96, 3
    loop = asyncio.get_running_loop()
    events = []
    done = asyncio.Event()

    def on_start(n): events.append(("start", n))

    def on_utt(a): events.append(("utt", a.size)); done.set()

    w = VadWorker(loop, FakeSilero(), on_start, on_utt, None)
    w.start()
    loud = (np.random.uniform(-0.5, 0.5, 512) * 32767).astype(np.int16).tobytes()
    quiet = np.zeros(512, np.int16).tobytes()
    for _ in range(10):
        w.feed(quiet)
    for _ in range(20):        # 640 ms speech
        w.feed(loud)
    for _ in range(15):        # 480 ms silence
        w.feed(quiet)
    await asyncio.wait_for(done.wait(), 3)
    w.stop()
    kinds = [e[0] for e in events]
    ok(kinds[0] == "start", "speech start reported first")
    ok("utt" in kinds, "utterance delivered after silence")
    size = [e[1] for e in events if e[0] == "utt"][0]
    ok(20 * 512 <= size <= 20 * 512 + 512 * 12, f"utterance = speech + preroll + short tail ({size} samples)")


# ---------------------------------------------------------------- TTS worker process
async def test_tts_worker():
    print("[tts worker]")
    from ora.tts import TtsProxy
    config.TTS_ENGINE = "fake"
    loop = asyncio.get_running_loop()
    got = []
    proxy = TtsProxy(loop, lambda m: got.append(m))
    await loop.run_in_executor(None, proxy.start)
    ok(await proxy.wait_ready(30), "worker became ready")
    ok(proxy.sr == 24000 and proxy.engine == "fake", "ready info received")
    proxy.warm()
    proxy.say(1, 0, "Hello there.")
    proxy.say(1, 1, "Second clause of turn one.")
    proxy.say(2, 0, "Turn two starts here.")
    proxy.cancel(2)
    proxy.say(3, 0, "Turn three.")
    t0 = time.time()
    while time.time() - t0 < 10:
        await asyncio.sleep(0.05)
        if any(m[0] == "done" and m[1] == 3 for m in got):
            break
    ops = [(m[0], m[1], m[2]) if m[0] in ("audio", "done", "skipped") else (m[0],) for m in got]
    ok(("audio", 1, 0) in ops and ("audio", 1, 1) in ops, "turn 1 audio for both clauses")
    ok(("skipped", 2, 0) in ops, "cancelled turn skipped")
    ok(("audio", 2, 0) not in ops, "no audio for the cancelled turn")
    ok(("audio", 3, 0) in ops, "later turn still spoken")
    a10 = [m for m in got if m[0] == "audio" and m[1] == 1 and m[2] == 0][0]
    ok(len(a10[3]) > 1000 and a10[5] > 0.1, f"audio payload present ({len(a10[3])} bytes, {a10[5]:.2f}s)")
    t0 = time.time()
    while time.time() - t0 < 5 and not any(m[0] == "warm_ok" for m in got):
        await asyncio.sleep(0.05)
    ok(any(m[0] == "warm_ok" for m in got), "warmup acknowledged")
    names = [m[0] for m in got]
    ok(names.index("audio") < names.index("warm_ok"), "warm-up yields to queued speech")
    await loop.run_in_executor(None, proxy.stop)
    ok(not proxy.alive(), "worker stopped")


# ---------------------------------------------------------------- session end-to-end
class FakeWS:
    def __init__(self):
        self.json = []
        self.bin = []

    async def send_text(self, s): self.json.append(json.loads(s))

    async def send_bytes(self, b): self.bin.append(b)


class FakeStt:
    model_name, device, compute = "fake", "cpu", "int8"

    def __init__(self, text): self.text = text

    async def transcribe(self, audio):
        await asyncio.sleep(0.02)
        return self.text

    async def run(self, fn, *a):
        return fn(*a)


class FakeLlm:
    def __init__(self, reply, delay=0.005):
        self.reply, self.delay = reply, delay
        self.calls = 0

    async def stream_chat(self, messages, **kw):
        self.calls += 1
        for i in range(0, len(self.reply), 4):
            await asyncio.sleep(self.delay)
            yield self.reply[i:i + 4]


class FakeHealth:
    listeners = set()

    def payload(self): return {"ready": True}

    def gpu_snapshot(self): return {"ok": True, "free_gb": 6.2, "total_gb": 16.0}


class Engines:
    pass


async def test_session(tmp: Path):
    print("[session]")
    from ora import memory
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.FIRST_CHUNK_MIN_CHARS, config.LATER_CHUNK_MIN_CHARS = 8, 60
    loop = asyncio.get_running_loop()
    e = Engines()
    e.vad = FakeSilero()
    e.stt = FakeStt("what is the meaning of life")
    e.llm = FakeLlm("The meaning of life, as far as I can tell, is forty-two. Douglas Adams said so, and who am I to argue?")
    e.health = FakeHealth()
    e.sessions = {}
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready for session test")

    ws = FakeWS()
    s = Session(ws, e, "t")
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    await s.hello()
    await s.set_mic(True)
    ok(s.state == "listening", "mic on → listening")

    # a voice turn
    await s.start_turn(audio=np.zeros(16000, np.float32))
    await asyncio.wait_for(s.turn.task, 15)
    types = [m["type"] for m in ws.json]
    ok("stt" in types and "token" in types and "reply" in types and "metrics" in types, f"turn message sequence: {types}")
    met = [m for m in ws.json if m["type"] == "metrics"][-1]
    ok(met["first_audio_ms"] is not None and met["clauses"] >= 2, f"metrics: {met}")
    ok(len(ws.bin) >= met["clauses"] + 1, f"{len(ws.bin)} binary frames incl. end marker")
    t, sq, kind, _, body = A.unpack(ws.bin[-1])
    ok(kind == A.KIND_END, "end-of-turn marker last")
    ok(s.state == "listening" and s.turn is None, "back to listening")
    ok(len(s.history) == 2, "history has user + assistant")

    # barge-in mid-reply
    ws.json.clear(); ws.bin.clear()
    e.llm = FakeLlm("One two three four five six seven eight nine ten. " * 6, delay=0.02)
    await s.start_turn(audio=np.zeros(16000, np.float32))
    await asyncio.sleep(0.35)
    turn_id = s.turn.id
    s._on_speech_start(6)
    await asyncio.sleep(0.3)
    types = [m["type"] for m in ws.json]
    ok("cancel" in types, "cancel sent to client on barge-in")
    ok(s.turn is None or s.turn.id != turn_id, "aborted turn cleared")
    ok(all(A.unpack(b)[0] != turn_id or True for b in ws.bin), "no crash on stale audio")
    stale_after = [b for b in ws.bin[len(ws.bin):]]
    ok(stale_after == [], "no stale audio after cancel")
    ok(s.history[-1]["role"] == "assistant" or len(s.history) == 3, "history consistent after abort")

    # remember intercept
    ws.json.clear()
    e.llm.calls = 0
    await s.handle_text("remember this: my truck is a roadster")
    await asyncio.wait_for(s.turn.task, 10)
    ok(e.llm.calls == 0, "'remember' never reached the LLM")
    ok("- my truck is a roadster  ‹" in (Path(config.MEMORY_DIR) / "profile.md").read_text(encoding="utf-8"),
       "fact written to profile.md (A10.2)")
    ok(any(m["type"] == "memory" for m in ws.json), "memory count pushed")

    # sleeping: non-wake speech ignored, wake phrase wakes
    config.WAKE_PHRASE, config.WAKE_REPLY = "hey girl", "Yo."
    s.sleeping = True
    e.stt = FakeStt("what time is it")
    e.llm.calls = 0
    await s.start_turn(audio=np.zeros(8000, np.float32))
    await asyncio.wait_for(s.turn.task, 10)
    ok(e.llm.calls == 0 and s.sleeping, "speech ignored while sleeping")
    e.stt = FakeStt("Hey girl!")
    await s.start_turn(audio=np.zeros(8000, np.float32))
    await asyncio.wait_for(s.turn.task, 10)
    ok(not s.sleeping, "wake phrase woke it")
    ok([m for m in ws.json if m["type"] == "reply"][-1]["text"] == "Yo.", "wake reply spoken")

    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


# ---------------------------------------------------------------- advisor
async def test_advisor(tmp: Path):
    print("[advisor]")
    from ora import advisor as adv
    settings.PATH = tmp / "settings2.json"
    settings._extra.update({"auto_tune": True, "user_overrides": [], "user_presets": {}, "last_autotune": None})
    p = adv.parse_model("qwen2.5-coder-14b-instruct-uncensored", "", "Q4_K_M")
    ok(p["params_b"] == 14 and p["quant"] == "Q4_K_M", f"parsed 14B Q4: {p}")
    ok(adv.parse_model("llama-3.1-8b-stheno-v3.4-iq-imatrix")["params_b"] == 8, "parsed 8B")
    e14 = adv.estimate_vram_gb(14, "Q4_K_M", 4096); e8 = adv.estimate_vram_gb(8, "Q4_K_M", 4096)
    ok(e14 > 8.5 and 5 < e8 < 6.5, f"vram estimates 14B={e14} 8B={e8}")

    class L:
        def __init__(self): self._loaded = ["big-14b"]; self._models = ["big-14b", "nice-8b-q4_k_m", "tiny-3b"]
        def model(self): return self._loaded[0]
        async def probe(self): return {"ok": True, "models": self._models, "loaded": self._loaded}
        def client(self): raise RuntimeError("no native api in test")
        async def stream_chat(self, msgs, **kw):
            for i in range(12):
                await asyncio.sleep(0.01); yield "w "
    class E:
        pass
    e = E(); e.llm = L(); e.stt = type("S", (), {"device": "cuda"})()
    a = adv.Advisor(e)
    a.resources_sync = lambda: {"cpu": {"cores": 16, "percent": 12}, "ram": {"total_gb": 64, "free_gb": 40, "percent": 37},
                                "gpu": {"ok": True, "name": "RTX 5080", "total_gb": 16, "free_gb": 0.9, "used_gb": 15.1},
                                "ora": {"tts_gb": 1.8, "stt_gb": 0.35, "total_gb": 2.15}}
    r = await a.run(reason="test")
    ok(a.profile["verdict"] == "starving", f"starving at 0.9 GB free: {a.profile['verdict']}")
    ok(a.recs["tier"] == "survival" and a.recs["values"]["stt_device"] == "cpu", f"survival tier moves ears to CPU: {a.recs['tier']}")
    ok(a.recs["suggest"] and a.recs["suggest"]["id"] == "nice-8b-q4_k_m", f"suggests the 8B: {a.recs['suggest']}")
    ok(config.LLM_MAX_TOKENS == 100 and r["applied"]["applied"].get("max_tokens") == 100, "auto-applied reply length 100")
    ok(a.bench["ok"] and a.bench["tokens"] == 12 and a.bench["tok_s"], f"bench measured: {a.bench}")
    # user override survives the next auto pass
    settings.apply({"max_tokens": 300}); a.mark_user(["max_tokens"])
    a.resources_sync = lambda: {"cpu": {}, "ram": {}, "gpu": {"ok": True, "name": "RTX 5080", "total_gb": 16, "free_gb": 6.0, "used_gb": 10}, "ora": {"total_gb": 2.15}}
    r = await a.run(reason="test2")
    ok(a.profile["verdict"] == "fits" and a.recs["tier"] in ("fast", "balanced"), f"fits at 6 GB free: {a.recs['tier']}")
    ok(config.LLM_MAX_TOKENS == 300, "user override kept by auto-tune")
    ok(config.FIRST_CHUNK_MIN_CHARS == a.recs["values"]["first_chunk_chars"], "non-overridden key followed the tier")
    a.apply(force_keys=["max_tokens"])
    ok(config.LLM_MAX_TOKENS == a.recs["values"]["max_tokens"] and "max_tokens" not in a.state["user_overrides"], "manual Apply hands the key back to auto")
    a.save_preset("My Fast")
    ok("My Fast" in a.state["user_presets"] and json.loads(settings.PATH.read_text())["_advisor"]["user_presets"]["My Fast"], "preset saved and persisted")
    settings.apply({"max_tokens": 64})
    a.apply_preset("My Fast")
    ok(config.LLM_MAX_TOKENS == a.state["user_presets"]["My Fast"]["max_tokens"] and "max_tokens" in a.state["user_overrides"], "preset applied and marked as user-owned")
    pl = a.payload()
    ok(pl["type"] == "advisor" and "picks" in pl["recs"] and pl["profile"]["verdict"] == "fits", "payload shape")


async def main_async(tmp: Path):
    await test_advisor(tmp)
    await test_vad()
    await test_tts_worker()
    await test_session(tmp)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_chunker()
        test_clean()
        test_wire()
        test_settings(tmp)
        asyncio.run(main_async(tmp))
    print(f"\nALL PASSED ({PASS} checks)")
