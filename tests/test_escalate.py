"""
A7 E2 headless tests — run with `python tests/test_escalate.py`.
"Think hard" parsing, first-event routing (tool call / [ASK_CLAUDE] tag /
tool JSON printed as text / plain text), LM Studio tool-call stream parsing,
the context Claude sees, the gates, and full turns through a real Session +
real TTS worker (fake engine) with a fake LM Studio and a fake Anthropic SSE
server: filler first, Claude clauses on the same turn, fallbacks (no key, cap,
401, mid-answer drop), barge-in, and the app's key handlers (key never echoed).
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_claude as TC                              # noqa: E402  (stubs httpx when missing; fake SSE server)
from ora import config, escalate as X, keystore as K, spend as SP, claude as C, llm as L  # noqa: E402

PASS = FAIL = 0
KEY = TC.KEY


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


async def agen(items, delay=0.0):
    for it in items:
        await asyncio.sleep(delay)
        yield it


# ================================================================== units =====
def parse_tests():
    print("'Think hard …' parsing")
    cases = {
        "Think hard about why the sky is blue": "Why the sky is blue",
        "ORA, think really hard: how many primes are under 100?": "How many primes are under 100?",
        "Okay ORA think harder about the bearing load on a 2 inch shaft": "The bearing load on a 2 inch shaft",
        "Ask Claude what a Fourier transform is": "What a Fourier transform is",
        "ask cloud whether tungsten is denser than gold": "Whether tungsten is denser than gold",
        "Can you think hard on this. What's 17 times 23?": "This. What's 17 times 23?",
        "Think hard and tell me what time it is.": "Tell me what time it is",
        "think hard, and then explain torque": "Explain torque",
        "think hard about that": "", "Think harder.": "", "think hard about it": "",
        "please think really hard about my last question": "",
    }
    for t, want in cases.items():
        got = X.parse_think(t)
        ok(got == want, f"{t!r} → {got!r}")
    for t in ["I need to think hard about this", "hello there", "what do you think", "think about dinner",
              "they asked Claude yesterday", "thinking hard is tiring"]:
        ok(X.parse_think(t) is None, f"not forced: {t!r}")


def live_tests():
    print("live-question router + deflection check")
    for t in ["What's the latest news on the oil situation?", "who won the F1 race last weekend", "what's the weather tomorrow",
              "How much is bitcoin trading at", "Did the Cowboys win last night", "what is the price of gold",
              "what's going on in the Middle East", "who is the current president of France", "when is the release date for GTA 6",
              "What's the situation with the Russian plague?", "any updates on the Ukraine war"]:
        ok(X.needs_live(t), f"live: {t!r}")
    for t in ["What's your favorite color?", "how do I calculate torque on a 2 inch shaft", "remember my wife likes tulips",
              "make me an image of a lighthouse", "tell me a joke", "what is a Fourier transform", "who was the first president",
              "explain eddy currents", "what time is it"]:
        ok(not X.needs_live(t), f"not live: {t!r}")
    for c in ["No idea, I'm just an AI, not a financial news source.", "I don't have access to real-time information.",
              "As of my last update, the price was", "I can't browse the internet,", "I don't have current news",
              "I think you're asking about something that happened after my training, buddy!",
              "Let me call askclaude to get an update for you.", "I'll check with Claude on that."]:
        ok(X.is_deflection(c), f"deflection: {c!r}")
    for c in ["I don't have personal preferences, but blue is nice.", "Sure, the answer is forty two.", "I don't have a body,",
              "Current flows from positive to negative."]:
        ok(not X.is_deflection(c), f"real answer: {c!r}")


def more_tests():
    print("'tell me more' follow-ups")
    for t in ["tell me more", "Okay, tell me more about that", "go on", "keep going", "what else?", "and then?", "can you elaborate", "more detail please"]:
        ok(X.is_more(t), f"follow-up: {t!r}")
    for t in ["tell me a joke", "what's more fun, golf or tennis", "more coffee", "go to bed"]:
        ok(not X.is_more(t), f"not a follow-up: {t!r}")


async def route_tests():
    print("first-event routing")
    r = await X.route(agen([("text", "Sure, "), ("text", "it's three.")]))
    rest = [e async for e in r.events] if r.events else []
    ok(r.kind == "local" and r.first == "Sure, " and rest == [("text", "it's three.")], "plain text → local, first chunk handed back, rest untouched")
    r = await X.route(agen([("tool_start", "ask_claude"), ("tool", "ask_claude", '{"question": "Why is the sky blue?"}')]))
    ok(r.kind == "escalate" and r.via == "tool" and r.question is None, "tool_start → escalate at once (before args finish)")
    ok(await X.collect_question(r, "fallback") == "Why is the sky blue?", "question collected from tool args")
    r = await X.route(agen([("text", "[AS"), ("text", "K_CLA"), ("text", "UDE] How do "), ("text", "tides work?")]))
    ok(r.kind == "escalate" and r.via == "tag", "[ASK_CLAUDE] split across deltas → escalate")
    ok(await X.collect_question(r, "x") == "How do tides work?", "tag question collected")
    r = await X.route(agen([("text", '<|python_tag|>{"name": "ask_claude", '), ("text", '"parameters": {"question": "What is \\"pi\\"?"}}')]))
    ok(r.kind == "escalate" and r.via == "json", "tool call printed as JSON text → escalate")
    ok(await X.collect_question(r, "x") == 'What is "pi"?', "question parsed from printed JSON")
    r = await X.route(agen([("text", "[1] first point")]))
    ok(r.kind == "local", "'[1] …' is not the tag → local")
    r = await X.route(agen([("text", "{oops}")]))
    ok(r.kind == "local", "short non-tool brace text → local")
    r = await X.route(agen([("tool_start", "something_else"), ("text", "Hi.")]))
    ok(r.kind == "local" and r.first == "Hi.", "unknown tool ignored")
    r = await X.route(agen([]))
    ok(r.kind == "empty", "empty stream → empty")
    r = await X.route(agen([("tool", "ask_claude", '{"question": "hi"}')]))
    ok(await X.collect_question(r, "What is the boiling point of mercury?") == "What is the boiling point of mercury?",
       "too-short tool question → falls back to what was said")


class LmFakeResp(TC.FakeResp):
    pass


async def lmstudio_stream_tests():
    print("LM Studio typed stream (tool-call deltas)")

    def chunk(delta, finish=None):
        return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})
    lines = [chunk({"role": "assistant"}),
             chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "ask_claude", "arguments": ""}}]}),
             chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"quest'}}]}),
             chunk({"tool_calls": [{"index": 0, "function": {"name": "ask_claude", "arguments": 'ion": "Why?"}'}}]}),
             chunk({}, "tool_calls"), "data: [DONE]"]
    http = TC.FakeHTTP(LmFakeResp(lines=lines), LmFakeResp(lines=[chunk({"content": "Hel"}), chunk({"content": "lo."}, "stop")]))
    lm = L.LmStudio()
    lm._client = http
    lm.model = lambda: "llama-3.1-8b"
    evs = [e async for e in lm.stream_events([{"role": "user", "content": "x"}], tools=[X.TOOL])]
    ok(evs == [("tool_start", "ask_claude"), ("tool", "ask_claude", '{"question": "Why?"}')],
       f"fragments → tool_start then one complete tool event ({evs})")
    body = http.calls[0]["json"]
    ok(body["tools"][0]["function"]["name"] == "ask_claude" and body["tool_choice"] == "auto", "tool schema sent to LM Studio")
    txt = [d async for d in lm.stream_chat([{"role": "user", "content": "x"}])]
    ok(txt == ["Hel", "lo."] and "tools" not in http.calls[1]["json"], "stream_chat still yields bare text, no tools")


def context_tests():
    print("what Claude sees")
    seed = [{"role": "user", "content": "OLD SESSION secret"}, {"role": "assistant", "content": "old reply"}]
    live = []
    for i in range(10):
        live += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    hist = seed + live + [{"role": "user", "content": "think hard about the current thing"}]
    ctx = X.build_context(hist, "The current thing", turns=3, exclude={id(m) for m in seed})
    ok([m["content"] for m in ctx] == ["q7", "a7", "q8", "a8", "q9", "a9", "The current thing"],
       "last 3 exchanges + the question; current raw utterance replaced")
    ctx = X.build_context(seed + [{"role": "user", "content": "now"}], "Q", turns=6, exclude={id(m) for m in seed})
    ok(ctx == [{"role": "user", "content": "Q"}], "earlier-session (seeded) rows never sent")
    cut = live[:4] + [{"role": "user", "content": "interrupted one"}, {"role": "user", "content": "now"}]
    ctx = X.build_context(cut, "Q", turns=6)
    ok([m["content"] for m in ctx] == ["q0", "a0", "q1", "a1", "Q"], "a barged-in question with no answer is dropped (no merged user rows)")
    ok(X.build_context(hist, "Q", turns=0)[-1]["content"] == "Q" and len(X.build_context(hist, "Q", turns=0)) == 1, "0 turns → question only")
    ts = time.mktime((2026, 10, 8, 8, 52, 0, 0, 0, -1))
    ok("Thursday, October 8, 2026, 8:52 AM" in X.claude_system(ts), f"Claude gets the local date + time: {X.now_line(ts)!r}")
    sysp = X.claude_system()
    ok(config.SYSTEM_PROMPT.strip()[:40] in sysp and "No markdown" in sysp, "Claude system = ORA personality + spoken-answer rules")


def gate_tests(tmp):
    print("gates")
    K.use_store(K.MemoryStore())
    SP._default = SP.Ledger(tmp / "gate.jsonl", cap=lambda: 15.0)
    ok(X.gate() == "no_key" and not X.offer_tool(), "no key → gate no_key, tool not offered")
    K.set_api_key(KEY)
    ok(X.gate() is None and X.offer_tool(), "key saved → gate open, tool offered")
    SP._default.record(model="claude-opus-5-5", usage=SP.Usage(output_tokens=750_000), purpose="agent", ms=1, ok=True)
    ok(X.gate() == "cap" and not X.offer_tool(), "at the cap → gate cap, tool not offered (no wasted hand-offs)")
    SP._default = SP.Ledger(tmp / "gate2.jsonl", cap=lambda: 15.0)
    config.A7_ENABLED = False
    ok(X.gate() == "disabled" and not X.offer_tool(), "switched off → disabled, tool not offered")
    config.A7_ENABLED = True


# ============================================================ session flows ====
class FakeWS:
    def __init__(self): self.json, self.bin = [], []
    async def send_text(self, s): self.json.append(json.loads(s))
    async def send_bytes(self, b): self.bin.append(b)
    def of(self, t): return [m for m in self.json if m["type"] == t]
    def tokens(self, turn): return "".join(m["text"] for m in self.json if m["type"] == "token" and m["turn"] == turn)


class FakeStt:
    model_name, device, compute = "fake", "cpu", "int8"
    async def transcribe(self, audio): return ""
    async def run(self, fn, *a): return fn(*a)


class FakeHealth:
    def payload(self): return {"ready": True}
    def gpu_snapshot(self): return {"ok": True, "free_gb": 6.0}


class ScriptLlm:
    """stream_events scripted per call; records what it was sent."""
    def __init__(self): self.scripts, self.calls = [], []
    def push(self, *events): self.scripts.append(list(events))
    async def stream_events(self, messages, *, tools=None, **kw):
        self.calls.append({"messages": messages, "tools": tools})
        script = self.scripts.pop(0) if self.scripts else [("text", "Local answer.")]
        for ev in script:
            await asyncio.sleep(0.002)
            yield ev
    async def stream_chat(self, messages, **kw):
        async for ev in self.stream_events(messages):
            if ev[0] == "text":
                yield ev[1]


class Engines:
    pass


class FakeVad:
    def load(self): pass
    def reset(self): pass
    def prob(self, f): return 0.0


async def wait_for(cond, limit=10.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return False


async def run_text(s, text, limit=20):
    await s.handle_text(text)
    t = s.turn
    await asyncio.wait_for(t.task, limit)
    return t


async def session_tests(tmp: Path):
    print("turns through a real Session + TTS worker (fake engine)")
    import numpy as np  # noqa: F401
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    loop = asyncio.get_running_loop()
    K.use_store(K.MemoryStore())
    K.set_api_key(KEY)
    led = SP.Ledger(tmp / "spend.jsonl", cap=lambda: float(config.A7_MONTHLY_CAP_USD))
    SP._default = led

    e = Engines()
    e.vad, e.stt, e.llm, e.health, e.sessions, e.studio = FakeVad(), FakeStt(), ScriptLlm(), FakeHealth(), {}, None
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    ws = FakeWS()
    s = Session(ws, e, "t")
    s.history = [{"role": "user", "content": "SEEDED from yesterday"}, {"role": "assistant", "content": "seeded reply"}]
    s._seed_rows = list(s.history)
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)

    def claude_with(*script):
        http = TC.FakeHTTP(*script)
        e.claude = C.ClaudeClient(http=http, ledger=led, key=K.get_api_key, retry_delay=0.0)
        return http

    # 1. easy question → local, tool offered, no Claude
    http = claude_with()
    e.llm.push(("text", "It's half past "), ("text", "three."))
    t = await run_text(s, "what time is it")
    ok(ws.tokens(t.id) == "It's half past three." and not http.calls, "easy question answered locally, Claude never called")
    ok(e.llm.calls[-1]["tools"] and e.llm.calls[-1]["tools"][0]["function"]["name"] == "ask_claude", "ask_claude tool offered (key saved)")
    ok(not ws.of("claude") and "claude" not in ws.of("metrics")[-1], "no Claude badge / metrics block on a local turn")

    # 2. the 8B calls the tool → filler first, Claude clauses on the same turn
    http = claude_with(TC.FakeResp(lines=TC.reply(["Rayleigh scattering. ", "Shorter blue light scatters more, ", "so the sky looks blue."]), delay=0.002))
    e.llm.push(("tool_start", "ask_claude"), ("tool", "ask_claude", '{"question": "Why is the sky blue, physically?"}'))
    t = await run_text(s, "why is the sky blue")
    toks = ws.tokens(t.id)
    filler = next(f for f in X.FILLERS if toks.startswith(f))
    ok(filler and toks.endswith("so the sky looks blue."), f"filler first, then Claude's answer, one turn: {toks[:70]!r}…")
    ok(t.clauses >= 3 and not t.pending and t.complete.is_set(), f"{t.clauses} clauses spoken on turn {t.id}")
    sent = http.calls[0]["json"]
    ok(sent["messages"][-1]["content"] == "Why is the sky blue, physically?", "Claude got the 8B's rewritten question")
    allc = json.dumps(sent)
    ok("SEEDED" not in allc and "seeded reply" not in allc, "earlier-session rows not sent to Claude")
    ok("what time is it" in allc and "half past three" in allc, "this session's recent exchanges sent as context")
    ok(sent["system"].split("Right now it is")[0] == X.claude_system().split("Right now it is")[0] and "Right now it is" in sent["system"],
       "Claude system prompt = personality + spoken rules + local time (no memory layers)")
    cl = [m for m in ws.of("claude") if m["turn"] == t.id]
    ok([m["state"] for m in cl] == ["asking", "done"] and cl[-1]["usd"] > 0 and cl[-1]["ok"], f"client told asking → done (${cl[-1]['usd']})")
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]
    ok(met.get("claude", {}).get("why") == "8b-tool" and met["claude"]["usd"] > 0, "turn metrics carry the Claude block")
    ok(s.history[-1]["content"].startswith("Rayleigh") and s.history[-2]["content"] == "why is the sky blue",
       "history: user line + Claude's answer (no filler) for follow-ups")
    ok(len(TC.rows(led)) == 1 and TC.rows(led)[0]["ok"], "one ledger row")

    # 3. filler pre-rendered → played from cache
    e.tts.prerender(X.FILLERS)
    ok(await wait_for(lambda: all(e.tts.cached_line(f) for f in X.FILLERS), 15), "all 4 fillers pre-rendered while idle")
    http = claude_with(TC.FakeResp(lines=TC.reply(["Fifty one. "])))
    e.llm.push(("tool_start", "ask_claude"), ("tool", "ask_claude", '{"question": "What is 17 times 3?"}'))
    t = await run_text(s, "what's seventeen times three")
    ok(t.first_audio_ms is not None and t.first_audio_ms < 200, f"cached filler → first audio {t.first_audio_ms:.0f} ms")

    # 4. "Think hard …" → no local LLM call at all
    n_llm = len(e.llm.calls)
    http = claude_with(TC.FakeResp(lines=TC.reply(["Use a dial indicator on the chuck. "])))
    t = await run_text(s, "Think hard about how to check lathe runout")
    ok(len(e.llm.calls) == n_llm, "'Think hard' never touched the local model")
    ok(http.calls[0]["json"]["messages"][-1]["content"] == "How to check lathe runout", "phrase stripped from the question")
    ok([m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]["why"] == "think-hard", "logged as think-hard")

    # 5. "think hard about that" → the previous question
    http = claude_with(TC.FakeResp(lines=TC.reply(["Again: dial indicator. "])))
    t = await run_text(s, "think hard about that")
    ok(http.calls[0]["json"]["messages"][-1]["content"] == "How to check lathe runout",
       f"bare 'think hard about that' → previous question ({http.calls[0]['json']['messages'][-1]['content']!r})")

    # 6. Claude 401 → filler, spoken reason, local answer, same turn
    body = json.dumps({"error": {"type": "authentication_error", "message": f"bad {KEY}"}}).encode()
    http = claude_with(TC.FakeResp(status=401, body=body))
    e.llm.push(("tool_start", "ask_claude"), ("tool", "ask_claude", '{"question": "Explain eddy currents"}'))
    e.llm.push(("text", "Eddy currents are loops of current induced in a conductor."))
    t = await run_text(s, "explain eddy currents")
    toks = ws.tokens(t.id)
    ok("Claude turned down the API key. Here's my best answer." in toks and toks.endswith("induced in a conductor."),
       f"401 → spoken reason + local answer: {toks[-90:]!r}")
    ok(e.llm.calls[-1]["tools"] is None, "fallback local call has no tool (no loop)")
    ok(any("local model answered" in m.get("text", "") for m in ws.of("notice")), "sticky notice says it fell back")
    ok(KEY not in json.dumps(ws.json), "key never sent to the browser")

    # 7. no key + think hard → no network, notice line, local answer
    K.clear_api_key()
    http = claude_with()
    e.llm.push(("text", "My best guess is about nine point eight."))
    t = await run_text(s, "think hard, what's gravity on Earth in metres per second squared")
    toks = ws.tokens(t.id)
    ok(not http.calls and toks.startswith("There's no Claude key saved yet. Here's my best answer."), f"no key → spoken notice first: {toks[:60]!r}")
    ok(toks.endswith("nine point eight.") and not any(toks.startswith(f) for f in X.FILLERS), "…then the local answer, no filler")
    ok(not e.llm.calls[-1]["tools"], "with no key the tool isn't offered")
    K.set_api_key(KEY)

    # 8. cap reached → same, without network
    config.A7_MONTHLY_CAP_USD = 0.001
    http = claude_with()
    e.llm.push(("text", "Locally: about three hundred thousand kilometres per second."))
    t = await run_text(s, "ask Claude how fast light is")
    ok(not http.calls and ws.tokens(t.id).startswith("This month's Claude budget is used up."), "cap → spoken, no request")
    config.A7_MONTHLY_CAP_USD = 15.0

    # 9. Claude drops mid-answer → keep what was said + lost line
    lines = TC.reply(["The first part is fine and long enough to be spoken right away. ", "And then "], stop=False)[:-6]
    lines += TC.sse([{"type": "error", "error": {"type": "api_error", "message": "boom"}}])
    http = claude_with(TC.FakeResp(lines=lines))
    t = await run_text(s, "think hard about soil pH for tomatoes")
    toks = ws.tokens(t.id)
    ok("The first part is fine and long enough" in toks and toks.rstrip().endswith(X.LOST_LINE), f"mid-answer drop → kept + '{X.LOST_LINE}'")
    ok(len(http.calls) == 1, "not retried after speech started")

    # 10. barge-in while Claude streams → stream closed, ledger row, turn cut
    rows0 = len(TC.rows(led))
    http = claude_with(TC.FakeResp(lines=TC.reply([f"Sentence number {i} is here. " for i in range(40)]), delay=0.03))
    await s.handle_text("think hard about the history of the lathe")
    t = s.turn
    ok(await wait_for(lambda: http.opened == 1 and t.clauses >= 2, 10), "Claude streaming")
    await s.abort_turn("barge-in")
    ok(await wait_for(lambda: http.closed == 1, 3), "barge-in closed the Claude stream")
    ok(await wait_for(lambda: len(TC.rows(led)) == rows0 + 1, 3) and TC.rows(led)[-1]["note"] == "cancelled",
       "cancelled call still billed in the ledger")

    # 11. tag fallback from a model that misfires tool calls
    http = claude_with(TC.FakeResp(lines=TC.reply(["Sixty four. "])))
    e.llm.push(("text", "[ASK_"), ("text", "CLAUDE] What is 4 cubed?"))
    t = await run_text(s, "four cubed")
    ok(http.calls and http.calls[0]["json"]["messages"][-1]["content"] == "What is 4 cubed?" and "[ASK" not in ws.tokens(t.id),
       "[ASK_CLAUDE] tag → hand-off, tag never spoken")

    # 11b. A7.1 — Claude searches: filler → "Looking that up." → answer, all one turn
    http = claude_with(TC.FakeResp(lines=TC.search_reply(), delay=0.002))
    t = await run_text(s, "think hard, who won the F1 race last weekend")
    toks = ws.tokens(t.id)
    ok(any(toks.startswith(f + " " + X.SEARCH_LINE) for f in X.FILLERS) and toks.endswith("Charles Leclerc third.")
       and "look that up" not in toks.lower().replace(X.SEARCH_LINE.lower(), ""), f"search turn spoken: {toks[:80]!r}…")
    req = http.calls[0]["json"]
    ok(req["tools"][0]["name"] == "web_search" and req["tools"][0]["max_uses"] == 2 and "You can search the web" in req["system"],
       "request carries the web_search tool + search rule")
    ok(any(m.get("state") == "searching" for m in ws.of("claude") if m["turn"] == t.id), "client told Claude is searching")
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]
    ok(met["searches"] == 1 and 0.03 < met["usd"] < 0.08, f"metrics: 1 search, ${met['usd']}")
    config.A7_WEB_SEARCH = False
    http = claude_with(TC.FakeResp(lines=TC.reply(["I can't check live results from here, sorry about that. "])))
    t = await run_text(s, "think hard, who won the F1 race last weekend")
    req = http.calls[0]["json"]
    ok("tools" not in req and "never guess" in req["system"], "search off → no tool, 'never guess' rule instead")
    config.A7_WEB_SEARCH = True

    # 11b-2. Claude comes back with no answer text → spoken reason + local answer, never silence
    http = claude_with(TC.FakeResp(lines=TC.search_reply(answer=(), stop="end_turn")))
    e.llm.push(("text", "I'm not sure what's happening there right now."))
    t = await run_text(s, "think hard, any updates on the comet")
    toks = ws.tokens(t.id)
    ok("Claude didn't send an answer back. Here's my best answer." in toks and toks.endswith("right now."),
       f"empty Claude answer → spoken + local fallback: {toks[-90:]!r}")

    # 11b-3. spoken-length safety net + "tell me more" goes back to Claude
    long = [f"Sentence number {i} has a few words in it. " for i in range(30)]
    http = claude_with(TC.FakeResp(lines=TC.reply(long)))
    t = await run_text(s, "think hard, explain the whole history of plague in Russia")
    toks = ws.tokens(t.id)
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]
    answer = toks.split(" ", 4)[-1]
    ok(met["clipped"] and met["ok"] and 600 <= len(toks) <= 700 and toks.rstrip().endswith("."),
       f"long answer stopped at a sentence end ({len(toks)} chars spoken, clipped, still ok)")
    ok(http.closed == 1, "clipping closed Claude's stream (no more tokens billed)")
    n_llm = len(e.llm.calls)
    http = claude_with(TC.FakeResp(lines=TC.reply(["In the fourteenth century the Black Death reached Russia via trade routes. "])))
    t = await run_text(s, "tell me more")
    sent = http.calls[0]["json"]
    ok(len(e.llm.calls) == n_llm and [m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]["why"] == "follow-up",
       "'tell me more' after a Claude answer → Claude")
    ok("Sentence number 3" in json.dumps(sent["messages"]), "follow-up carries Claude's previous answer as context")
    http = claude_with()
    e.llm.push(("text", "Sure, here's a joke."))
    await run_text(s, "tell me a joke")
    e.llm.push(("text", "There's not much more to it."))
    t = await run_text(s, "tell me more")
    ok(not http.calls and ws.tokens(t.id) == "There's not much more to it.", "'tell me more' after a local answer stays local")

    # 11c. E3 fix — live question routed straight to Claude, no local model call
    n_llm = len(e.llm.calls)
    http = claude_with(TC.FakeResp(lines=TC.search_reply(query="oil price news October 2026",
                                                         answer=("Oil is up about three percent this week ", "on supply worries."))))
    t = await run_text(s, "What's the latest news on the oil situation?")
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]
    ok(len(e.llm.calls) == n_llm and met["why"] == "live" and met["searches"] == 1, "news question → Claude with search, 8B never asked")
    # deflection rescue — the 8B opens with "No idea, I'm just an AI…" → hand off, never spoken or shown
    http = claude_with(TC.FakeResp(lines=TC.reply(["The Strait of Hormuz carries about a fifth of the world's oil. "])))
    e.llm.push(("text", "No idea, I'm just "), ("text", "an AI, not a news source. "), ("text", "But I can chat about other things."))
    t = await run_text(s, "tell me about the hormone stream")
    toks = ws.tokens(t.id)
    met = [m for m in ws.of("metrics") if m["id"] == t.id][-1]["claude"]
    ok(met["why"] == "8b-deflect" and "No idea" not in toks and "Strait of Hormuz" in toks,
       f"8B deflection caught before it was spoken → Claude answered: {toks[:70]!r}")
    ok(X.TOOL_HINT in e.llm.calls[-1]["messages"][0]["content"], "tool hint added to the 8B system prompt when the tool is offered")
    # a normal 'I don't have…' answer is still spoken locally
    http = claude_with()
    # the exact 15:21 failure: 8B talks about calling the tool instead of calling it
    http = claude_with(TC.FakeResp(lines=TC.reply(["Here's the latest on that: the talks resumed on Monday in Geneva. "])))
    e.llm.push(("text", "I think you're asking about something "), ("text", "that happened after my training, buddy! "),
               ("text", "Let me call askclaude to get an update for you."))
    t = await run_text(s, "tell me about the thing with the Russian plague thing")
    toks = ws.tokens(t.id)
    ok("after my training" not in toks and "askclaude" not in toks and "Geneva" in toks, f"'after my training … call askclaude' → handed off: {toks[:60]!r}")
    http = claude_with()
    e.llm.push(("text", "I don't have personal preferences, "), ("text", "but teal is lovely."))
    t = await run_text(s, "What's your favorite color?")
    ok(not http.calls and ws.tokens(t.id) == "I don't have personal preferences, but teal is lovely.", "ordinary local answer untouched")

    # 12. switched off → "think hard" is just text for the 8B
    config.A7_ENABLED = False
    http = claude_with()
    e.llm.push(("text", "Okay, thinking: it's fine."))
    t = await run_text(s, "think hard about dinner")
    ok(not http.calls and ws.tokens(t.id) == "Okay, thinking: it's fine." and not e.llm.calls[-1]["tools"],
       "A7 off → no hand-off, no tool, phrase goes to the local model")
    config.A7_ENABLED = True

    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


# ======================================================== app key handlers ====
async def app_tests(tmp: Path):
    print("app: key handlers + status payload")
    stub = types.ModuleType("fastapi")

    class _Any:
        def __init__(self, *a, **k): pass
        def __getattr__(self, n): return lambda *a, **k: (lambda f: f)
        def __call__(self, *a, **k): return self
    stub.FastAPI = _Any; stub.Request = object; stub.WebSocket = object
    stub.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
    resp = types.ModuleType("fastapi.responses"); resp.FileResponse = object; resp.JSONResponse = object
    stat = types.ModuleType("fastapi.staticfiles"); stat.StaticFiles = _Any
    sys.modules.setdefault("fastapi", stub); sys.modules.setdefault("fastapi.responses", resp)
    sys.modules.setdefault("fastapi.staticfiles", stat)
    try:
        from ora import app as APP
    except Exception as exc:
        ok(False, f"import ora.app with a stub fastapi ({type(exc).__name__}: {exc})")
        return
    K.use_store(K.MemoryStore())
    led = SP.Ledger(tmp / "app.jsonl", cap=lambda: 15.0)
    sent, notices = [], []

    class S:
        async def send_json(self, o): sent.append(o)
        async def notice(self, t, level="info"): notices.append((level, t))
    sess = S()
    APP.engines.sessions = {"x": sess}
    APP.engines.tts = None
    models = json.dumps({"data": [{"id": "claude-opus-5-5"}]}).encode()
    APP.engines.claude = C.ClaudeClient(http=TC.FakeHTTP(TC.FakeResp(body=models)), ledger=led, key=K.get_api_key)
    st = APP.claude_status()
    ok(st["key_saved"] is False and st["cap"] == 15.0 and st["model"] == "claude-opus-5-5", f"status before: {st}")
    await APP.handle_control(sess, {"type": "claude_key_set", "key": f'  "{KEY}" '})
    ok(K.get_api_key() == KEY, "key_set → stored cleaned")
    last = [m for m in sent if m["type"] == "claude_status"][-1]
    ok(last["key_saved"] and last["verify"]["ok"] and last["verify"]["model_listed"], "status broadcast: saved + verified")
    ok(KEY not in json.dumps(sent) and KEY not in json.dumps(notices), "key never echoed to the browser or notices")
    ok(any("saved and verified" in t for _, t in notices), "notice: saved and verified")
    await APP.handle_control(sess, {"type": "claude_key_set", "key": "nope"})
    ok(any(l == "warn" and "not saved" in t for l, t in notices) and K.get_api_key() == KEY, "junk key rejected, old key kept")
    APP.engines.claude = C.ClaudeClient(http=TC.FakeHTTP(TC.FakeResp(status=401, body=b'{"error":{"type":"authentication_error","message":"x"}}')),
                                        ledger=led, key=K.get_api_key)
    await APP.handle_control(sess, {"type": "claude_status", "verify": True})
    last = [m for m in sent if m["type"] == "claude_status"][-1]
    ok(last["verify"]["kind"] == "auth", "Test button → verify reports auth failure")
    await APP.handle_control(sess, {"type": "claude_key_clear"})
    ok(K.get_api_key() is None and not [m for m in sent if m["type"] == "claude_status"][-1]["key_saved"], "key_clear → removed + broadcast")
    from ora import settings as ST
    keys = [k for k, v in ST.SCHEMA.items() if v["attr"].startswith("A7_")]
    ok(sorted(keys) == ["ask_claude", "claude_cap", "claude_context", "claude_effort", "claude_live", "claude_model", "claude_search", "claude_search_max"],
       f"Tune › Brain rows: {keys}")
    a, _ = ST.apply({"claude_cap": 250, "claude_context": "3"}, persist=False)
    ok(config.A7_MONTHLY_CAP_USD == 100.0 and config.A7_CONTEXT_TURNS == 3, f"cap clamped to 100, context coerced: {a}")
    ST.apply({"claude_cap": 15, "claude_context": 6}, persist=False)


def main():
    parse_tests()
    live_tests()
    more_tests()
    asyncio.run(route_tests())
    asyncio.run(lmstudio_stream_tests())
    context_tests()
    with tempfile.TemporaryDirectory() as d:
        gate_tests(Path(d))
        asyncio.run(session_tests(Path(d)))
        asyncio.run(app_tests(Path(d)))
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
