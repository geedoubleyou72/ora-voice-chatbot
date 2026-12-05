"""
A12 V1 headless tests — run with `python tests/test_vision.py`.

Phrases (vision lines vs 40+ ordinary chat lines), picture shapes (OpenAI /
Anthropic), frame checks, screen grab seam, cost lines, then full turns through
a real Session + real TTS worker (fake engine) with a scripted LM Studio and a
fake Anthropic server: camera look (frame from the "tab"), screen look, camera
timeout / blocked / barge-in (camera closed), text-only model, Claude ask-first
(yes / no / silence / unclear), "look again", and discard — no pixels in
history, the transcript jsonl or ora.db. App: ws routing, pre-warm, settings.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_claude as TC                               # noqa: E402  (httpx stub + fake Anthropic SSE)
import test_escalate as TE                             # noqa: E402  (FakeWS, ScriptLlm, Engines, …)
from ora import config, vision as V, claude as C, escalate as X, keystore as K, spend as SP  # noqa: E402
from PIL import Image                                  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


def jpeg(w=1280, h=720, color=(180, 60, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# ================================================================ phrases ====
VISION = [
    ("What do you see?", "camera"), ("look at this", "camera"), ("Hey ORA, look at me.", "camera"),
    ("what am I holding", "camera"), ("Can you see me?", "camera"), ("can you see this", "camera"),
    ("What do you see in this picture?", "camera"), ("take a look", "camera"), ("have a look at this", "camera"),
    ("what can you see", "camera"), ("What in my holding?", "camera"), ("could you see anything", "camera"), ("what am I wearing", "camera"),
    ("Look at this, what is it?", "camera"), ("okay look at this thing", "camera"),
    ("look at my screen", "screen"), ("What's on my screen?", "screen"), ("read my screen", "screen"),
    ("can you see my screen", "screen"), ("what is on the screen right now", "screen"),
    ("check out my monitor", "screen"), ("what do you see on my screen", "screen"),
]
NOT_VISION = [
    "I see what you mean", "can you see why this fails", "what do you see as the biggest risk",
    "look at this problem: I have a list of numbers and I need to find the two that add up to ten quickly",
    "take a look at the code I pasted", "what do you see in the data", "can you see me tomorrow at 3",
    "do you see what I mean", "can you see the problem with that plan", "what do you see happening next year",
    "make me an image of a red fox", "show me a picture of a 1967 Mustang", "draw me a robot playing chess",
    "what time is it", "tell me a joke", "I'm looking at this from a different angle", "see you later",
    "what's the weather like", "remember that my truck is in the shop", "forget that", "think hard about lathe runout",
    "what did we talk about yesterday", "I saw a movie last night", "let me see", "we'll see",
    "what do you think about that", "picture this: a city on mars", "I had a dream about the ocean",
    "how do I see my browser history", "can you see if the server is up", "look, I just want a straight answer",
    "it looks good to me", "what does it look like outside", "watch this space", "my vision is blurry today",
    "work mode", "voice mode", "stop", "never mind", "is the screen protector worth it",
    "ask Claude what this error means", "what is this", "think hard about what that is",
    "what's a good monitor for photo editing",
]


def parse_tests():
    print("phrases")
    bad = [(t, s, V.parse(t)) for t, s in VISION if (V.parse(t) is None or V.parse(t).src != s)]
    ok(not bad, f"{len(VISION)} vision lines → right source" + (f" — misses: {bad}" if bad else ""))
    hits = [(t, V.parse(t)) for t in NOT_VISION if V.parse(t) is not None]
    ok(not hits and len(NOT_VISION) >= 40, f"{len(NOT_VISION)} ordinary lines stay chat" + (f" — false looks: {hits}" if hits else ""))
    lk = V.parse("Ask Claude what this is, look at this")
    ok(lk and lk.claude and lk.src == "camera", "naming Claude → ask-first flag")
    lk = V.parse("think hard, what's on my screen")
    ok(lk and lk.claude and lk.src == "screen", "'think hard' + screen → screen look, Claude flag")
    ok(not V.parse("what do you see").claude, "no Claude flag without the name")
    lk = V.parse("look again", "screen")
    ok(lk and lk.again and lk.src == "screen" and lk.question == "What's on my screen?", "'look again' re-captures the last source (screen)")
    ok(V.parse("take another look").src == "camera", "'take another look' defaults to the camera")
    ok(V.parse("so, " * 12 + "what do you see") is None, "phrase buried in a long sentence → chat")


# ================================================================ shapes ====
def shape_tests():
    print("picture shapes + frames")
    f = V.Frame(jpeg=jpeg(64, 48), w=64, h=48, src="camera")
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "reply"}, {"role": "user", "content": "what am I holding"}]
    out = V.with_picture(msgs, f)
    ok(out[:3] == msgs[:3] and msgs[3]["content"] == "what am I holding", "system + history untouched (prompt cache), input not mutated")
    c = out[3]["content"]
    ok(isinstance(c, list) and c[0] == {"type": "text", "text": "what am I holding"} and c[1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/"),
       "last user message = [text, image_url data URI]")
    blk = V.claude_block(f)
    ok(blk["type"] == "image" and blk["source"]["media_type"] == "image/jpeg" and blk["source"]["data"] == f.b64, "Anthropic image block")

    fr = V.frame_from_b64("data:image/jpeg;base64," + b64(jpeg(1280, 720)), "camera", 768)
    ok((fr.w, fr.h) == (768, 432), f"1280×720 from the tab re-shrunk to {fr.w}×{fr.h}")
    fr = V.frame_from_b64(b64(jpeg(640, 480)), "camera", 768)
    ok((fr.w, fr.h) == (640, 480), "a frame already ≤ 768 kept as sent")
    png = io.BytesIO(); Image.new("RGB", (900, 900)).save(png, "PNG")
    fr = V.frame_from_b64(b64(png.getvalue()), "camera", 768)
    ok(fr.jpeg[:2] == b"\xff\xd8" and fr.w == 768, "a PNG is re-encoded to JPEG")
    for bad, kind in (("", "empty"), ("bm90IGFuIGltYWdl", "bad_image")):
        try:
            V.frame_from_b64(bad, "camera", 768); ok(False, f"{kind} refused")
        except V.VisionError as e:
            ok(e.kind == kind and e.spoken, f"{kind} → VisionError with a spoken line")
    old = config.VISION_MAX_FRAME_BYTES; config.VISION_MAX_FRAME_BYTES = 1000
    try:
        V.frame_from_b64(b64(jpeg(800, 800, (1, 2, 3))) * 3, "camera", 768); ok(False, "oversized refused")
    except V.VisionError as e:
        ok(e.kind == "too_big", "oversized frame refused before decoding")
    config.VISION_MAX_FRAME_BYTES = old

    g = V.grab_screen(1536, _grab=lambda: Image.new("RGB", (5120, 2160), (20, 30, 40)))
    ok((g.w, g.h) == (1536, 648) and g.src == "screen" and g.jpeg[:2] == b"\xff\xd8", f"5120×2160 screen → {g.w}×{g.h} JPEG (V0 size)")
    if sys.platform != "win32":
        try:
            V.grab_screen(1536); ok(False, "non-Windows grab refused")
        except V.VisionError as e:
            ok(e.kind == "not_windows", "screen grab outside Windows → clear VisionError")
    try:
        V.grab_screen(1536, _grab=lambda: (_ for _ in ()).throw(OSError("screen locked")))
    except V.VisionError as e:
        ok(e.kind.startswith("grab_failed") and e.spoken == "I couldn't capture the screen.", "grab failure → spoken line")
    th = V.thumb_url(g)
    ok(th.startswith("data:image/jpeg;base64,") and len(th) < 20000, f"thumbnail data URL {len(th)} chars")

    print("cost + Claude message shapes")
    ok(V.claude_image_tokens(768, 576) == 590, "768×576 ≈ 590 Anthropic image tokens")
    usd = V.cost_estimate(V.Frame(jpeg=b"", w=768, h=576, src="camera"), 3000, "claude-opus-5-5")
    ok(0.004 < usd < 0.02, f"camera picture + context at Opus ≈ ${usd:.4f}")
    real = V.cost_estimate(V.Frame(jpeg=b"", w=768, h=432, src="camera"), 4453, "claude-opus-5-5", search=True)
    ok(0.018 < real < 0.03, f"V2 call (4,453 chars + 768×432 + search tool) estimated ${real:.4f} — billed $0.0221")
    ok(V.spoken_cost(0.005) == "About half a cent." and V.spoken_cost(0.011) == "About a cent." and V.spoken_cost(0.04) == "About 4 cents."
       and V.spoken_cost(0.001) == "Well under a cent.", "spoken cost lines")
    norm, _ = C.normalize_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                                    {"role": "user", "content": [blk, {"type": "text", "text": "what is it"}]}])
    ok(norm[-1]["content"][0]["type"] == "image" and norm[-1]["content"][1] == {"type": "text", "text": "what is it"},
       "normalize keeps the image block on the question")
    norm, _ = C.normalize_messages([{"role": "user", "content": "first"}, {"role": "user", "content": [blk, {"type": "text", "text": "x"}]}])
    ok(len(norm) == 1 and [b["type"] for b in norm[0]["content"]] == ["text", "image", "text"], "same-role merge keeps the picture")
    big = V.Frame(jpeg=jpeg(768, 576), w=768, h=576, src="camera")
    chars = C.content_chars([V.claude_block(big), {"type": "text", "text": "abc"}])
    ok(abs(chars - (590 * SP.CHARS_PER_TOKEN + 3)) < 2, f"cost check counts the picture as ~590 tokens, not {len(big.b64)} base64 chars")
    ctx = X.build_context([{"role": "user", "content": "q"}], "what is it", image=blk)
    ok(ctx[-1]["content"][0] is blk and ctx[-1]["content"][1]["text"] == "what is it", "build_context puts the picture on the question only")
    ok(X.build_context([{"role": "user", "content": "q"}], "plain")[-1]["content"] == "plain", "no image → plain string as before")


# ================================================================ answer cap ====
async def cap_tests():
    print("answer length cap")
    async def gen(parts):
        for p in parts:
            yield ("text", p)
    async def run(parts, n=2):
        info = {"cut": False}; out = ""
        from ora import talkrules
        async for ev in talkrules.apply(gen(parts), cap=n, info=info):
            out += ev[1]
        return out, info["cut"]
    for parts, want, cut in [
        (["You're holdin' a green flash", "light. Looks like you're showing me", " what you got. Got that basement vibe."],
         "You're holdin' a green flashlight. Looks like you're showing me what you got.", True),
        (["A skull mug. ", "Dr. Who would ", "love it! Extra."], "A skull mug. Dr. Who would love it!", True),
        (["It's 3.5 inches wide. Nice."], "It's 3.5 inches wide. Nice.", False),
        (["Made in 2020. Second one. Third."], "Made in 2020. Second one.", True),
        (["Just one sentence"], "Just one sentence", False),
    ]:
        out, c = await run(parts)
        ok(out == want and c == cut, f"cap 2 → {out!r} (cut {c})")


# ================================================================ sessions ====
class VisionLlm(TE.ScriptLlm):
    def __init__(self):
        super().__init__()
        self.kind, self.kw, self.completes = "vlm", [], []
    def model(self): return "qwen/qwen3.5-9b"
    def model_type(self, m=None): return self.kind
    async def stream_events(self, messages, *, tools=None, **kw):
        self.kw.append(kw)
        async for ev in super().stream_events(messages, tools=tools, **kw):
            yield ev
    async def complete(self, messages, **kw):
        self.completes.append((messages, kw)); return ""


def pixels_in(obj) -> bool:
    s = json.dumps(obj) if not isinstance(obj, str) else obj
    return "/9j/" in s or "base64," in s


async def session_tests(tmp: Path):
    print("turns through a real Session + TTS worker (fake engine)")
    from ora.session import Session
    from ora.tts import TtsProxy
    from ora import memory
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.VISION_CAPTURE_TIMEOUT_S = 1.0
    config.VISION_CLAUDE_ASK_S = 20.0
    loop = asyncio.get_running_loop()
    K.use_store(K.MemoryStore()); K.set_api_key(TC.KEY)
    led = SP.Ledger(tmp / "spend.jsonl", cap=lambda: float(config.A7_MONTHLY_CAP_USD))
    SP._default = led
    e = TE.Engines()
    e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = TE.FakeVad(), TE.FakeStt(), VisionLlm(), TE.FakeHealth(), {}, None
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    ws = TE.FakeWS()
    s = Session(ws, e, "t")
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    e.claude = C.ClaudeClient(http=TC.FakeHTTP(), ledger=led, key=K.get_api_key, retry_delay=0.0)

    async def start(text):
        await s.handle_text(text)
        return s.turn

    async def finish(t, limit=20):
        await asyncio.wait_for(asyncio.shield(t.task), limit)
        return t

    async def tab_sends(t, data=None, **extra):
        okk = await TE.wait_for(lambda: any(m["type"] == "look" and m["turn"] == t.id for m in ws.json), 5)
        await s.look_frame({"type": "look_frame", "turn": t.id, "data": data or ("data:image/jpeg;base64," + b64(jpeg())),
                            "w": 768, "h": 432, "label": "Logitech BRIO", "open_ms": 410, "settle_ms": 700, "closed_ms": 1180, **extra})
        return okk

    # 1. camera look → frame from the tab → 9B sees it on this message only
    e.llm.push(("text", "A red "), ("text", "multimeter."))
    t = await start("what am I holding")
    ok(await tab_sends(t), "server asked the tab for one camera frame")
    look = [m for m in ws.of("look") if m["turn"] == t.id][0]
    ok(look["src"] == "camera" and look["px"] == 768 and look["settle_ms"] == 400, f"look request: {look}")
    await finish(t)
    toks = ws.tokens(t.id)
    ok(toks.startswith("Let me look.") and toks.endswith("A red multimeter."), f"filler then the answer, one turn: {toks!r}")
    call = e.llm.calls[-1]
    last = call["messages"][-1]["content"]
    ok(isinstance(last, list) and last[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"), "picture rode on the last user message")
    ok(all(isinstance(m["content"], str) for m in call["messages"][:-1]), "system + history sent as plain text")
    ok(V.SYSTEM_HINT["camera"] not in call["messages"][0]["content"] and last[0]["text"].startswith(V.SYSTEM_HINT["camera"])
       and last[0]["text"].endswith("Grant: what am I holding"), "brief rides on the picture's message; system prompt untouched (prompt cache)")
    ok(call["tools"] is None and e.llm.kw[-1].get("max_tokens") == config.VISION_MAX_TOKENS, "no hand-off tool, short answer cap")
    vs = [m for m in ws.of("vision") if m["turn"] == t.id]
    ok([m["state"] for m in vs] == ["looking", "seen"] and vs[1]["thumb"].startswith("data:image/jpeg") and (vs[1]["w"], vs[1]["h"]) == (768, 432),
       "UI told looking → seen (+ 192 px thumbnail)")
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]
    ok(met.get("vision", {}).get("src") == "camera" and met["vision"]["w"] == 768 and met["vision"].get("answer_audio_ms") is not None,
       f"metrics carry vision (answer audio {met['vision'].get('answer_audio_ms')} ms vs filler {met['first_audio_ms']} ms)")
    ok(met["vision"]["answer_audio_ms"] >= met["first_audio_ms"], "answer audio measured past the filler")
    ok(s.history[-2:] == [{"role": "user", "content": "what am I holding"}, {"role": "assistant", "content": "A red multimeter."}],
       "history keeps the words only")
    ok(not pixels_in(s.history) and not pixels_in(met), "no pixels in history or metrics")
    ok(not s._vs()["wait"], "frame waiter cleared")

    # 1b. a chatty answer stops after 2 sentences — spoken, shown and kept
    e.llm.push(("text", "A green flashlight. "), ("text", "You're showing it to me. "), ("text", "Got that basement-lab vibe behind ya."))
    t = await start("what am I holding")
    await tab_sends(t); await finish(t)
    ok(ws.tokens(t.id).strip() == "Let me look. A green flashlight. You're showing it to me." and
       s.history[-1]["content"] == "A green flashlight. You're showing it to me.", "answer cut at 2 sentences (tokens, history)")

    # 2. screen look (server grab, no tab involved)
    grabbed = []
    real = V.grab_screen
    V.grab_screen = lambda px: grabbed.append(px) or real(px, _grab=lambda: Image.new("RGB", (5120, 2160), (9, 9, 9)))
    e.llm.push(("text", "That's Chrome on the A12 notes."))
    n_look = len(ws.of("look"))
    t = await finish(await start("what's on my screen"))
    ok(grabbed == [1536] and len(ws.of("look")) == n_look, "screen grabbed by the server at 1536 px (tab not asked)")
    last = e.llm.calls[-1]["messages"][-1]["content"]
    ok(isinstance(last, list) and last[0]["text"].startswith(V.SYSTEM_HINT["screen"]), "screen picture + screen brief")
    ok([m for m in ws.of("vision") if m["turn"] == t.id][-1]["w"] == 1536, "thumbnail message reports 1536×648")

    # 3. look again → screen again
    e.llm.push(("text", "Still Chrome."))
    t = await finish(await start("look again"))
    ok(len(grabbed) == 2 and e.llm.calls[-1]["messages"][-1]["content"][0]["text"].endswith("Grant: What's on my screen?"), "'look again' re-grabbed the screen")
    V.grab_screen = real

    # 4. camera timeout → spoken line, camera told to close, LLM untouched
    n_calls = len(e.llm.calls)
    t = await start("what do you see")
    await finish(t)
    ok(ws.tokens(t.id).strip() == "Let me look. I couldn't reach the camera." and len(e.llm.calls) == n_calls, "no frame in time → 'I couldn't reach the camera.'")
    ok(any(m["type"] == "look_cancel" and m["turn"] == t.id for m in ws.json), "look_cancel sent on timeout (tab closes the camera)")
    ok([m for m in ws.of("vision") if m["turn"] == t.id][-1]["state"] == "failed", "UI told failed")

    # 5. Chrome blocks the camera
    t = await start("look at me")
    await TE.wait_for(lambda: any(m["type"] == "look" and m["turn"] == t.id for m in ws.json), 5)
    await s.look_failed({"type": "look_failed", "turn": t.id, "error": "NotAllowedError", "message": "Permission denied"})
    await finish(t)
    ok("camera is blocked in Chrome" in ws.tokens(t.id), "NotAllowedError → 'The camera is blocked in Chrome…'")
    ok(not any(m["type"] == "look_cancel" and m["turn"] == t.id for m in ws.json), "no look_cancel after the tab already failed")

    # 6. permission prompt → the tab extends the wait past the 1 s timeout
    e.llm.push(("text", "A coffee mug."))
    t = await start("can you see this")
    await TE.wait_for(lambda: any(m["type"] == "look" and m["turn"] == t.id for m in ws.json), 5)
    await s.look_status({"type": "look_status", "turn": t.id, "state": "prompt"})
    await asyncio.sleep(1.4)
    ok(not t.task.done(), "still waiting 1.4 s in (Chrome's allow prompt is up)")
    await tab_sends(t)
    await finish(t)
    ok(ws.tokens(t.id).endswith("A coffee mug."), "answered after Grant clicked Allow")

    # 7. barge-in mid-look → camera closed, a late frame is dropped quietly
    t = await start("what am I holding")
    await TE.wait_for(lambda: any(m["type"] == "look" and m["turn"] == t.id for m in ws.json), 5)
    await s.abort_turn("superseded")
    await asyncio.sleep(0.1)
    ok(any(m["type"] == "look_cancel" and m["turn"] == t.id for m in ws.json), "talking over ORA mid-look → look_cancel (camera off)")
    await s.look_frame({"type": "look_frame", "turn": t.id, "data": b64(jpeg())})
    ok(not s._vs()["wait"], "late frame dropped, nothing waiting")

    # 8. text-only model → says so, never opens the camera
    e.llm.kind = "llm"
    n_look = len(ws.of("look"))
    t = await finish(await start("what do you see"))
    ok("can't see pictures" in ws.tokens(t.id) and len(ws.of("look")) == n_look, "text-only model → 'can't see pictures', camera untouched")
    e.llm.kind = "vlm"

    # 9. vision off → ordinary chat
    config.VISION_ENABLED = False
    e.llm.push(("text", "I can't see anything, I'm a voice."))
    n_look = len(ws.of("look"))
    t = await finish(await start("what do you see"))
    ok(len(ws.of("look")) == n_look and isinstance(e.llm.calls[-1]["messages"][-1]["content"], str), "Vision off → line goes to chat, no camera")
    config.VISION_ENABLED = True

    # 10. idiom stays chat
    e.llm.push(("text", "Fair."))
    n_look = len(ws.of("look"))
    await finish(await start("I see what you mean"))
    ok(len(ws.of("look")) == n_look, "'I see what you mean' never opens the camera")

    # 11. Claude named → ask first; "yes" → picture to Claude
    http = TC.FakeHTTP(TC.FakeResp(lines=TC.reply(["That's a Fluke 87 multimeter. "])))
    e.claude = C.ClaudeClient(http=http, ledger=led, key=K.get_api_key, retry_delay=0.0)
    n_llm = len(e.llm.calls)
    t = await start("ask Claude what this is")
    await tab_sends(t)
    await finish(t)
    ask = ws.tokens(t.id)
    ok(ask.startswith("Let me look. Send this picture to Claude?") and ("cent" in ask), f"asked first: {ask!r}")
    ok(not http.calls and len(e.llm.calls) == n_llm, "nothing sent anywhere before the yes")
    ok(s._vs()["pending"] is not None and [m for m in ws.of("vision") if m["turn"] == t.id][-1]["state"] == "ask", "picture held for the answer")
    t = await finish(await start("yes"))
    body = http.calls[0]["json"] if http.calls else {}
    lastc = body.get("messages", [{}])[-1].get("content")
    ok(isinstance(lastc, list) and lastc[0]["type"] == "image" and lastc[1]["text"] == "ask Claude what this is", "yes → Claude got the picture + the question")
    ok(not any(isinstance(m["content"], list) for m in body.get("messages", [])[:-1]), "earlier rows sent as text")
    ok(V.CLAUDE_HINT["camera"] in body.get("system", ""), "Claude told it's a webcam picture")
    ok(ws.tokens(t.id).startswith("Sending it.") and "Fluke 87" in ws.tokens(t.id), "spoken: 'Sending it.' then Claude's answer")
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]
    ok(met.get("claude", {}).get("why") == "vision" and met.get("vision", {}).get("src") == "camera", "turn logged as a Claude vision turn")
    rows = TC.rows(led)
    ok(rows and rows[-1]["purpose"] == "vision" and rows[-1]["usd"] > 0, f"ledger row purpose vision ${rows[-1]['usd'] if rows else 0}")
    ok(s._vs()["pending"] is None, "held picture dropped after use")
    ok(s.history[-2]["content"] == "ask Claude what this is" and not pixels_in(s.history), "history: the question, no pixels")

    # 12. "no" → answered locally with the picture
    e.llm.push(("text", "Looks like a multimeter."))
    t = await start("ask Claude what this is")
    await tab_sends(t); await finish(t)
    t = await finish(await start("no"))
    ok(ws.tokens(t.id) == "Looks like a multimeter." and isinstance(e.llm.calls[-1]["messages"][-1]["content"], list), "no → the 9B answered from the picture")

    # 13. silence → answered locally after the wait
    config.VISION_CLAUDE_ASK_S = 0.4
    e.llm.push(("text", "It's a multimeter."))
    n_calls = len(e.llm.calls)
    t = await start("ask Claude what this is")
    await tab_sends(t); await finish(t)
    ok(await TE.wait_for(lambda: len(e.llm.calls) > n_calls and s.turn is None and "It's a multimeter." in "".join(m.get("text", "") for m in ws.of("token")), 6),
       "no answer in the wait → ORA answered locally on its own")
    ok(isinstance(e.llm.calls[-1]["messages"][-1]["content"], list) and s._vs()["resume"] is None and s._vs()["pending"] is None,
       "…with the picture, then dropped it")
    config.VISION_CLAUDE_ASK_S = 20.0

    # 14. unclear reply → picture dropped, the line is ordinary chat
    e.llm.push(("text", "Sure, here's a joke."))
    t = await start("ask Claude what this is")
    await tab_sends(t); await finish(t)
    t = await finish(await start("tell me a joke instead"))
    ok(s._vs()["pending"] is None and isinstance(e.llm.calls[-1]["messages"][-1]["content"], str), "unclear reply → picture dropped, normal turn")

    # 15. no key → Claude named but answered locally with the picture (no ask)
    K.clear_api_key() if hasattr(K, "clear_api_key") else K.use_store(K.MemoryStore())
    e.llm.push(("text", "Local look."))
    t = await start("ask Claude what this is")
    await tab_sends(t); await finish(t)
    ok(ws.tokens(t.id) == "Let me look. Local look." and s._vs()["pending"] is None, "no Claude key → local answer, no ask")
    K.set_api_key(TC.KEY)

    # 16. reset drops a held picture
    t = await start("ask Claude what this is")
    await tab_sends(t); await finish(t)
    await s.reset()
    ok(s._vs()["pending"] is None and s._vs()["timer"] is None, "New conversation drops the held picture + timer")

    # 17. discard: transcript jsonl + ora.db hold no pixels; route tagged
    memory.stop_archive() if hasattr(memory, "stop_archive") else None
    files = list((tmp / "mem").rglob("*.jsonl"))
    text = "".join(f.read_text(encoding="utf-8") for f in files)
    ok(files and not pixels_in(text), f"conversation jsonl ({len(files)} file(s)) holds no pixels")
    routes = [json.loads(l).get("route") for l in text.splitlines() if l.strip().startswith("{") and '"route"' in l]
    ok("vision-camera" in routes and "vision-screen" in routes and "claude-camera" in routes, f"routes tagged: {sorted(set(r for r in routes if r))}")
    turns = (ROOT / "logs" / "metrics" / "turns.jsonl")
    if turns.exists():
        ok(not pixels_in(turns.read_text(encoding="utf-8")[-200000:]), "turns.jsonl holds no pixels")
    await s.close()
    e.tts.stop() if hasattr(e.tts, "stop") else None


# ================================================================ app ====
async def app_tests():
    print("app: ws routing, pre-warm, settings")
    from ora import app as APP, settings as ST
    got = []

    class S:
        async def look_frame(self, o): got.append(("frame", o["turn"]))
        async def look_failed(self, o): got.append(("failed", o["turn"]))
        async def look_status(self, o): got.append(("status", o["turn"]))
    for t in ("look_frame", "look_failed", "look_status"):
        await APP.handle_control(S(), {"type": t, "turn": 7})
    ok(got == [("frame", 7), ("failed", 7), ("status", 7)], "look_frame / look_failed / look_status routed")
    ok({"look_frame", "look_failed", "look_status"} <= APP._INLINE_CONTROLS, "handled inline (never queued behind settings)")

    llm = VisionLlm()
    APP.engines.llm, APP.engines.ready, APP.engines.sessions, APP.engines.studio = llm, True, {}, None
    APP.engines.vision_warm = ""
    await APP._vision_prewarm("boot")
    ok(len(llm.completes) == 1 and isinstance(llm.completes[0][0][0]["content"], list) and llm.completes[0][1]["max_tokens"] == 1,
       "pre-warm: one 64 px picture, 1 token")
    await APP._vision_prewarm("model changed")
    ok(len(llm.completes) == 1, "once per model")
    APP.engines.vision_warm = ""; llm.kind = "llm"
    await APP._vision_prewarm("boot")
    ok(len(llm.completes) == 1, "text-only model never pre-warmed")
    llm.kind = "vlm"; llm.pin = "qwen3.6-35b"
    await APP._vision_prewarm("boot")
    ok(len(llm.completes) == 1, "work mode (pinned model) never pre-warmed")
    llm.pin = ""

    sch = ST.SCHEMA
    ok(sch["camera_id"]["type"] == "device" and sch["camera_label"]["section"] == "audio", "camera id + name persisted (Tune › Audio)")
    ok(all(sch[k]["section"] == "brain" for k in ("vision_enabled", "vision_camera_px", "vision_screen_px")), "Vision rows in Tune › Brain")
    a, _ = ST.apply({"vision_screen_px": 9999, "vision_camera_px": 768}, persist=False)
    ok(config.VISION_SCREEN_PX == 2048 and config.VISION_CAMERA_PX == 768, "sizes clamped")
    ST.apply({"vision_screen_px": 1536}, persist=False)

    from ora.llm import LmStudio
    lm = LmStudio()

    class R:
        status_code = 200
        def __init__(self, d): self.d = d
        def json(self): return self.d

    class H:
        async def get(self, url, timeout=None):
            return R({"data": [{"id": "qwen/qwen3.5-9b", "type": "vlm", "state": "loaded"}, {"id": "llama-3.1-8b", "type": "llm", "state": "not-loaded"}]})
    lm._client = H()
    p = await lm.probe()
    ok(p["model_type"] == "vlm" and lm.model_type("llama-3.1-8b") == "llm" and lm.model_type("nope") == "", "LM Studio type per model (vlm / llm / unknown)")


def main():
    parse_tests()
    shape_tests()
    asyncio.run(cap_tests())
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(session_tests(Path(d)))
    asyncio.run(app_tests())
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
