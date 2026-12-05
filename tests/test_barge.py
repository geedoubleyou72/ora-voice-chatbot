"""
Barge-in headless tests — run with `python tests/test_barge.py`.
ORA's voice is cloned from Grant's, so while she talks the voiceprint can't tell
him from her echo (real log 2026-10-08 18:22: his interruptions scored 0.10–0.40
against a 0.32–0.40 bar and were all ignored). Now a sub-bar clip is transcribed
and compared with what ORA is saying: different words = Grant → stop, say the
pre-rendered apology, listen. Same words / noise = her echo → keep talking.
Real Session + TTS worker (fake engine), fake speaker / VAD / STT / LLM.
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_escalate as TE                      # noqa: E402  (fakes + httpx stub)
from ora import config, keystore as K          # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class Spk:
    def __init__(self): self.score = 0.27
    def active(self): return True
    async def check(self, audio, *, ora_speaking, want_emb=False):
        bar = 0.40 if ora_speaking else 0.25
        return {"ok": self.score >= bar, "score": self.score, "bar": bar, "ms": 11, "secs": audio.size / 16000}


class Stt(TE.FakeStt):
    def __init__(self): self.heard = ""
    async def transcribe(self, audio): return self.heard


LONG = ("For bigger traps, do heavy shrugs, rack pulls and farmer carries. Keep the reps between eight and twelve. "
        "Rest about ninety seconds between sets. Add face pulls for balance and eat enough protein every day. ") * 3


async def main_async(tmp: Path):
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem"); config.HIBERNATE_MINUTES = 0; config.TTS_ENGINE = "fake"
    config.BARGE_CHECK_S = 0.05
    config.TALK_MAX_SENTENCES = 0                     # A14 cap off: these tests need a long reply to talk over
    K.use_store(K.MemoryStore())                      # no Claude key: plain local turns
    loop = asyncio.get_running_loop()
    e = TE.Engines()
    e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), Stt(), TE.ScriptLlm(), TE.FakeHealth(), {}, None
    e.speaker = Spk()
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    ws = TE.FakeWS()
    s = Session(ws, e, "t"); s.history = []; s._seed_rows = []
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    s.vad.snapshot = lambda: np.zeros(12000, np.float32)
    e.tts.prerender([config.BARGE_APOLOGY])
    ok(await TE.wait_for(lambda: e.tts.cached_line(config.BARGE_APOLOGY) is not None, 10), "apology pre-rendered")

    async def talking():
        e.llm.push(*[("text", w + " ") for w in LONG.split(" ")])
        await s.handle_text("how about my traps")
        assert await TE.wait_for(lambda: s.turn is not None and s.turn.first_audio_ms is not None and s.turn.clauses >= 2, 10)
        return s.turn

    # 1. the 18:22 case — his words over hers, voiceprint below the bar
    t = await talking()
    e.speaker.score, e.stt.heard = 0.27, "You're not listening."
    s._on_speech_start(10)
    ok(await TE.wait_for(lambda: t.cancelled, 3), "talking over ORA (score 0.27 < 0.40, different words) → she stops")
    sorry = lambda: [m for m in ws.json if m["type"] == "token" and m["text"] == "Sorry." and m["turn"] > t.id]
    ok(await TE.wait_for(lambda: bool(sorry()), 2), "…then says 'Sorry.'")
    ap_id = sorry()[0]["turn"] if sorry() else -1
    met = None
    await TE.wait_for(lambda: any(m["type"] == "metrics" and m["id"] == ap_id for m in ws.json), 3)
    met = next((m for m in ws.json if m["type"] == "metrics" and m["id"] == ap_id), None)
    ok(met is not None and met["first_audio_ms"] is not None and met["first_audio_ms"] < 100,
       f"apology played from the pre-rendered cache (first audio {met and met['first_audio_ms']} ms)")
    cancels = [m for m in ws.json if m["type"] == "cancel" and m["turn"] == t.id]
    ok(cancels and cancels[0]["reason"] == "barge-in", "client told to cut playback (barge-in)")

    # then his finished sentence goes through even though the apology may still be playing
    s.speaking_until = time.time() + 2
    e.llm.push(("text", "Got it, I'll listen."))
    e.stt.heard = "You're not listening to me at all"
    await s._gate_then_turn(np.zeros(32000, np.float32))
    nt = s.turn
    ok(nt is not None and nt.source == "voice", "his utterance is accepted while ORA's audio is still going (words differ)")
    await asyncio.wait_for(nt.task, 10)
    s.speaking_until = 0

    # 2. her own echo — words match what she's saying → keep talking
    t = await talking()
    e.speaker.score, e.stt.heard = 0.31, "rack pulls and farmer carries"
    s._on_speech_start(10)
    await asyncio.sleep(0.4)
    ok(not t.cancelled, "echo of ORA's own words → she keeps talking")
    # 3. noise Whisper turns into 'Thank you.' → keep talking
    e.stt.heard = "Thank you."
    s._on_speech_start(10)
    await asyncio.sleep(0.4)
    ok(not t.cancelled, "Whisper noise ('Thank you.') → she keeps talking")
    # 4. a single clear word that isn't hers ('Stop') → stop
    e.stt.heard = "Stop."
    s._on_speech_start(10)
    ok(await TE.wait_for(lambda: t.cancelled, 3), "one clear word of yours ('Stop.') → she stops")
    await TE.wait_for(lambda: s.turn is None, 3)

    # 5. voiceprint over the bar → stop (as before), no transcript needed
    t = await talking()
    e.speaker.score, e.stt.heard = 0.55, ""
    s._on_speech_start(10)
    ok(await TE.wait_for(lambda: t.cancelled, 3), "voiceprint match while ORA talks → she stops (no transcript needed)")
    await TE.wait_for(lambda: s.turn is None, 3)

    # 6. apology switched off → stop silently
    config.BARGE_APOLOGY = ""
    t = await talking()
    e.speaker.score, e.stt.heard = 0.2, "hold on a second"
    s._on_speech_start(10)
    ok(await TE.wait_for(lambda: t.cancelled, 3), "stops")
    await asyncio.sleep(0.3)
    ok(not [m for m in ws.json if m["type"] == "token" and m["text"] == "Sorry." and m["turn"] > t.id], "no apology when it's switched off")
    config.BARGE_APOLOGY = "Sorry."

    # 7. ORA silent (and no interruption in the last 3 s): a low score is still just not Grant (gate unchanged)
    await TE.wait_for(lambda: s.turn is None, 3)
    s.speaking_until = 0; s._barge_at = 0.0
    n = len([m for m in ws.json if m["type"] == "stt"])
    e.speaker.score, e.stt.heard = 0.02, "who are you"     # under the trust-window relief too
    await s._gate_then_turn(np.zeros(32000, np.float32))
    await asyncio.sleep(0.2)
    ok(len([m for m in ws.json if m["type"] == "stt"]) == n, "ORA silent + not your voice → still ignored (TV / other people)")

    # 8. A12 V2 (2026-10-12 18:26): her short "Let me look." came back, scored OVER the bar and cut her off
    s._said = (s._said or "") + " Let me look."
    s.speaking_until = time.time() + 2
    n = len([m for m in ws.json if m["type"] == "stt"])
    e.speaker.score, e.stt.heard = 0.55, "Let me look."
    await s._gate_then_turn(np.zeros(12800, np.float32))          # 0.8 s
    await asyncio.sleep(0.2)
    ok(len([m for m in ws.json if m["type"] == "stt"]) == n and s.turn is None, "her own short line over the bar while she talks → ignored as echo")
    e.llm.push(("text", "Okay."))
    e.speaker.score, e.stt.heard = 0.55, "Hang on."
    await s._gate_then_turn(np.zeros(12800, np.float32))
    ok(s.turn is not None and s.turn.source == "voice", "his short line over the bar while she talks → still a turn")
    await asyncio.wait_for(s.turn.task, 10)
    s.speaking_until = 0
    e.llm.push(("text", "Sure."))
    e.speaker.score, e.stt.heard = 0.55, "Let me look."
    await s._gate_then_turn(np.zeros(12800, np.float32))
    ok(s.turn is not None, "ORA silent → no echo check (the same words are Grant's)")
    await asyncio.wait_for(s.turn.task, 10)

    # 9. 2026-10-12 19:54: he keeps talking before ORA has made a sound → no barge-in, no "Sorry.",
    #    his two pieces are answered as one line
    s.speaking_until = 0; s._said = ""
    await TE.wait_for(lambda: s.turn is None, 3)
    slow = e.llm.stream_events
    async def slow_events(messages, *, tools=None, **kw):
        await asyncio.sleep(1.2)
        async for ev in slow(messages, tools=tools, **kw):
            yield ev
    e.llm.stream_events = slow_events
    e.speaker.score, e.stt.heard = 0.55, "Hey, what's up?"
    n_sorry = len([m for m in ws.json if m["type"] == "token" and m["text"] == "Sorry."])
    await s._gate_then_turn(np.zeros(16000, np.float32))
    t1 = s.turn
    await asyncio.sleep(0.3)
    ok(t1 is not None and t1.first_audio_ms is None and not s.ora_speaking(), "reply queued but no sound yet → ORA isn't 'speaking'")
    s._on_speech_start(10)
    await asyncio.sleep(0.2)
    ok(not t1.cancelled, "his next words don't count as talking over her")
    e.llm.stream_events = slow
    e.llm.push(("text", "Not much. What's next?"))
    e.speaker.score, e.stt.heard = 0.30, "And then what?"
    await s._gate_then_turn(np.zeros(12800, np.float32))
    t2 = s.turn
    await asyncio.wait_for(t2.task, 10)
    ok(t1.cancelled and t2.user_text == "Hey, what's up? And then what?", f"answered as one line: {t2.user_text!r}")
    ok(len([m for m in ws.json if m["type"] == "token" and m["text"] == "Sorry."]) == n_sorry, "no 'Sorry.' for it")
    users = [m["content"] for m in s.history if m["role"] == "user"]
    ok(users[-1] == "Hey, what's up? And then what?" and "Hey, what's up?" not in users[:-1][-1:], "history holds the joined line once")

    # 10. apology at most once per 20 s
    s._sorry_at = 0.0
    sorry_n = lambda: len([m for m in ws.json if m["type"] == "token" and m["text"] == "Sorry."])
    n0 = sorry_n()
    for heard in ("Wait a second.", "No, listen to me."):
        t = await talking()
        e.speaker.score, e.stt.heard = 0.2, heard
        s._on_speech_start(10)
        await TE.wait_for(lambda: t.cancelled, 3)
        await TE.wait_for(lambda: s.turn is None, 3)
        await asyncio.sleep(0.3)
    ok(sorry_n() - n0 == 1, f"two interruptions in a row → one 'Sorry.' ({sorry_n() - n0})")

    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


def units():
    print("echo check")
    from ora.session import Session
    s = Session.__new__(Session)
    s._said = "For bigger traps, do heavy shrugs, rack pulls and farmer carries."
    ok(s._is_echo("rack pulls and farmer carries"), "her words → echo")
    ok(s._is_echo("heavy shrugs rack"), "fragment of her words → echo")
    ok(not s._is_echo("you're not listening"), "his words → not echo")
    ok(not s._is_echo("wait wait stop"), "'wait wait stop' → not echo")
    ok(s._is_echo("") and s._is_echo("Thank you.") and s._is_echo("um"), "empty / Whisper noise → treated as echo (don't stop)")
    ok(not s._is_echo("Stop."), "single clear word not in her text → stop")
    ok(s._is_echo("traps"), "single word she just said → echo")
    from ora.sess.base import Turn
    import asyncio as _a
    loop = _a.new_event_loop(); _a.set_event_loop(loop)
    s.speaking_until = 0.0
    s.turn = Turn("voice", "hey"); s.turn.audio_started = True
    ok(not s.ora_speaking(), "clause queued, no audio yet → not speaking (19:54 case)")
    s.turn.first_audio_ms = 900.0
    ok(s.ora_speaking(), "first audio out → speaking")
    s.turn = None; loop.close(); _a.set_event_loop(None)


def main():
    units()
    print("barge-in through a real Session")
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(main_async(Path(d)))
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
