"""
A11 tests — run with `python tests/test_workmode.py`.
Covers: the "work mode" / "voice mode" parser, model matching, the <think>
filter, reasoning in the LM Studio stream, WorkMode enter/leave/rollback
order, the session end to end (switch → text reply → switch back) with the
fake voice engine, memory never seeding work replies into the voice brain,
and the watchdog holding off while work mode is on.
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

from ora import config, workmode          # noqa: E402
from ora.llm import LmStudio, ThinkFilter, strip_think   # noqa: E402

PASSED = FAILED = 0


def ok(cond, msg):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("  ok  ", msg)
    else:
        FAILED += 1
        print("  FAIL", msg)


# ----------------------------------------------------------------- parser
def test_parse():
    print("[parse]")
    for t in ["work mode", "Work mode.", "switch to work mode", "Okay, work mode please", "enter work mode",
              "let's do work mode", "Go into work mode now", "Hey ORA, work mode."]:
        ok(workmode.parse(t) == "on", f"on: {t!r}")
    for t in ["voice mode", "Voice mode.", "exit work mode", "back to voice", "switch back to voice mode",
              "turn off work mode", "Okay, leave work mode.", "go back to voice"]:
        ok(workmode.parse(t) == "off", f"off: {t!r}")
    for t in ["what is work mode for", "I had a lot of work today", "", "tell me about voice mode settings in detail",
              "work", "mode", "my voice is tired"]:
        ok(workmode.parse(t) is None, f"none: {t!r}")


def test_pick():
    print("[pick model]")
    keys = ["qwen/qwen3.5-9b", "qwen/qwen3.6-35b-a3b", "meta-llama-3.1-8b-instruct-abliterated"]
    ok(workmode.pick_model(keys, "35b-a3b") == "qwen/qwen3.6-35b-a3b", "substring match")
    ok(workmode.pick_model(keys, "35B-A3B") == "qwen/qwen3.6-35b-a3b", "case-insensitive")
    ok(workmode.pick_model(keys + ["qwen/qwen3.5-9b-mlx"], "qwen/qwen3.5-9b") == "qwen/qwen3.5-9b", "exact key wins")
    ok(workmode.pick_model(keys, "70b") == "", "no match → ''")
    ok(workmode.pick_model(keys, "") == "", "empty want → ''")


# ----------------------------------------------------------------- thinking
def test_think():
    print("[think filter]")
    f = ThinkFilter()
    shown = hidden = ""
    for piece in ["Hel", "lo <thi", "nk>secret plan</th", "ink> world", " <", "b>bold"]:
        a, b = f.feed(piece)
        shown, hidden = shown + a, hidden + b
    shown += f.flush()
    ok(shown == "Hello  world <b>bold", f"shown text without the think block: {shown!r}")
    ok(hidden == "secret plan", f"hidden = reasoning: {hidden!r}")
    f = ThinkFilter()
    a, b = f.feed("<think>never closed")
    ok(a == "" and f.flush() == "", "unterminated think block never shown")
    ok(strip_think("<think>x\ny</think>\n\nAnswer.").strip() == "Answer.", "strip_think whole reply")
    ok(strip_think("if a < b: pass") == "if a < b: pass", "a lone '<' survives")
    f = ThinkFilter()
    a, _ = f.feed("x <")
    ok(a == "x ", "partial tag held back")
    ok(f.flush() == "<", "held '<' released at the end")


class _Resp:
    def __init__(self, lines): self.status_code, self.lines = 200, lines
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def aread(self): return b""
    async def aiter_lines(self):
        for ln in self.lines:
            yield ln


class _Client:
    def __init__(self, lines): self.lines, self.bodies = lines, []
    def stream(self, method, url, json=None):
        self.bodies.append(json)
        return _Resp(self.lines)


def _sse(delta, finish=None):
    return "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]})


async def test_stream_reasoning():
    print("[stream reasoning]")
    lines = [_sse({"reasoning_content": "Let me think"}), _sse({"reasoning_content": " about it."}),
             _sse({"content": "<think>inline</think>"}), _sse({"content": "The answer"}),
             _sse({"content": " is 4."}, "stop"), "data: [DONE]"]
    llm = LmStudio()
    llm.pin = "qwen/qwen3.6-35b-a3b"
    c = _Client(lines)
    llm.client = lambda: c
    evs = [e async for e in llm.stream_events([{"role": "user", "content": "2+2"}])]
    ok([e for e in evs if e[0] == "text"] == [("text", "The answer"), ("text", " is 4.")], f"voice stream: text only {evs}")
    ok(not any(e[0] == "think" for e in evs), "no think events unless asked")
    ok(llm.reasoning_chars == len("Let me think about it.") + len("inline"), f"reasoning counted: {llm.reasoning_chars}")
    ok(c.bodies[0]["model"] == "qwen/qwen3.6-35b-a3b", "pinned model sent to LM Studio")
    evs = [e async for e in llm.stream_events([{"role": "user", "content": "2+2"}], reasoning=True)]
    ok("".join(e[1] for e in evs if e[0] == "think") == "Let me think about it.inline", "work stream yields think events")
    llm.pin = ""
    config.LLM_MODEL = "voice-model"
    ok(llm.model() == "voice-model", "pin cleared → settings model again")
    config.LLM_MODEL = ""


# ----------------------------------------------------------------- WorkMode
class FakeLlm:
    """LM Studio stand-in: loaded set, records the order of calls."""
    def __init__(self, order, keys=("qwen/qwen3.5-9b", "qwen/qwen3.6-35b-a3b"), loaded=("qwen/qwen3.5-9b",),
                 load_ok=True, reply="Here you go:\n```python\nprint('hello')\n```\nDone.", think=""):
        self.order, self.keys, self.loaded = order, list(keys), list(loaded)
        self.load_ok, self.reply, self.think = load_ok, reply, think
        self.pin, self.reasoning_chars, self.calls, self.last_messages = "", 0, 0, None

    def model(self): return self.pin or (self.loaded[0] if self.loaded else "")
    async def probe(self): self.order.append("probe"); return {"ok": True}
    async def downloaded(self): return [{"key": k, "loaded": k in self.loaded} for k in self.keys]

    async def unload_all(self):
        self.order.append("unload:" + ",".join(self.loaded))
        done = [{"model": m, "instance_id": m, "context_length": 4096, "flash_attention": True} for m in self.loaded]
        self.loaded = []
        return {"ok": True, "unloaded": done}

    async def load(self, model, *, context_length=None, timeout=300.0):
        self.order.append(f"load:{model}@{context_length}")
        if not self.load_ok:
            return {"ok": False, "ms": 5.0, "error": "out of memory"}
        self.loaded.append(model)
        return {"ok": True, "ms": 1234.0}

    async def reload(self, inst, timeout=180.0):
        self.order.append("reload:" + ",".join(i["model"] for i in inst))
        self.loaded += [i["model"] for i in inst]
        return {"ok": True, "ms": 10.0}

    async def stream_events(self, messages, *, tools=None, max_tokens=None, temperature=None, reasoning=False):
        self.calls += 1
        self.last_messages = messages
        self.order.append(f"chat:{self.model()}")
        if self.think and reasoning:
            for i in range(0, len(self.think), 50):
                await asyncio.sleep(0.002)
                yield ("think", self.think[i:i + 50])
        for i in range(0, len(self.reply), 5):
            await asyncio.sleep(0.004)
            yield ("text", self.reply[i:i + 5])

    async def stream_chat(self, messages, **kw):
        async for e in self.stream_events(messages):
            if e[0] == "text":
                yield e[1]


class FakeTts:
    def __init__(self, order, ok_=True): self.order, self.ok_ = order, ok_
    async def park(self, on=True, timeout=60.0, **kw):
        self.order.append("park" if on else "unpark")
        return {"ok": self.ok_} if self.ok_ else {"ok": False, "error": "worker gone"}


class Eng:
    pass


async def test_workmode_unit():
    print("[WorkMode]")
    config.WORK_MODEL, config.WORK_CONTEXT = "35b-a3b", 16384
    order = []
    e = Eng(); e.llm, e.tts = FakeLlm(order), FakeTts(order)
    w = workmode.WorkMode(e)
    r = await w.enter()
    ok(r["ok"] and w.active and e.llm.pin == "qwen/qwen3.6-35b-a3b", f"enter ok, pinned: {r}")
    ok(order[:3] == ["park", "unload:qwen/qwen3.5-9b", "load:qwen/qwen3.6-35b-a3b@16384"],
       f"order: park voice → unload live brain → load work model ({order})")
    ok(not w.busy, "not busy after enter")
    r2 = await w.enter()
    ok(r2.get("already"), "second enter is a no-op")
    order.clear()
    r = await w.leave()
    ok(r["ok"] and not w.active and e.llm.pin == "", f"leave ok, unpinned: {r}")
    ok(order[:3] == ["unload:qwen/qwen3.6-35b-a3b", "unpark", "reload:qwen/qwen3.5-9b"],
       f"order: unload work model → voice back → live brain back ({order})")
    ok(e.llm.loaded == ["qwen/qwen3.5-9b"], "LM Studio holds the live brain again")

    # load fails → full rollback
    order.clear()
    e.llm = FakeLlm(order, load_ok=False)
    r = await w.enter()
    ok(not r["ok"] and not w.active and e.llm.pin == "", f"failed load → still voice mode: {r.get('error')}")
    ok("unpark" in order and "reload:qwen/qwen3.5-9b" in order, f"rollback restored voice + live brain ({order})")
    ok("out of memory" in r["error"], "error names the cause")

    # 2026-10-12 20:08: work model load timed out, and the live brain's reload failed → retried, verified
    config.WORK_RELOAD_RETRY_S = 0.01

    class FlakyLlm(FakeLlm):
        def __init__(self, order, fails, stuck=False):
            super().__init__(order, load_ok=False)
            self.fails, self.stuck = fails, stuck
        async def load(self, model, *, context_length=None, timeout=300.0):
            self.order.append(f"load:{model}@{context_length}")
            if self.stuck:
                self.loaded.append(model)                # LM Studio kept loading it after the timeout
            return {"ok": False, "ms": 5.0, "error": "ReadTimeout"}
        async def reload(self, inst, timeout=180.0):
            self.order.append("reload:" + ",".join(i["model"] for i in inst))
            if self.fails > 0:
                self.fails -= 1
                return {"ok": False, "ms": 10.0, "error": "qwen/qwen3.5-9b: ReadTimeout"}
            self.loaded += [i["model"] for i in inst]
            return {"ok": True, "ms": 10.0}
        async def loaded_instances(self):
            return [{"model": m} for m in self.loaded]

    order.clear()
    e.llm = FlakyLlm(order, fails=2, stuck=True)
    r = await w.enter()
    ok(not r["ok"] and order.count("reload:qwen/qwen3.5-9b") == 3 and e.llm.loaded == ["qwen/qwen3.5-9b"],
       f"reload retried until the live brain is back, half-loaded work model cleared ({order}, loaded {e.llm.loaded})")
    ok("and your chat model" not in r["error"], "error doesn't claim the chat model is missing when it came back")
    order.clear()
    e.llm = FlakyLlm(order, fails=9)
    r = await w.enter()
    ok(not r["ok"] and order.count("reload:qwen/qwen3.5-9b") == 3 and "load it in LM Studio" in r["error"],
       f"3 failed reloads → he's told to load it: {r['error']}")

    # no matching model → nothing touched
    order.clear()
    e.llm = FakeLlm(order, keys=("qwen/qwen3.5-9b",))
    r = await w.enter()
    ok(not r["ok"] and order == [], f"no work model downloaded → nothing parked or unloaded ({order})")
    ok("35b-a3b" in r["error"], "error says what it looked for")

    # shutdown in work mode → live brain handed back
    order.clear()
    e.llm = FakeLlm(order)
    await w.enter()
    order.clear()
    await w.shutdown()
    ok(order == ["unload:qwen/qwen3.6-35b-a3b", "reload:qwen/qwen3.5-9b"] and not w.active,
       f"shutdown: work model out, live brain back, voice untouched ({order})")


# ----------------------------------------------------------------- session
class FakeWS:
    def __init__(self): self.json, self.bin = [], []
    async def send_text(self, s): self.json.append(json.loads(s))
    async def send_bytes(self, b): self.bin.append(b)
    def of(self, t): return [m for m in self.json if m["type"] == t]


class FakeStt:
    model_name, device, compute = "fake", "cpu", "int8"
    def __init__(self, text="hi"): self.text = text
    async def transcribe(self, audio): return self.text
    async def run(self, fn, *a): return fn(*a)


class FakeHealth:
    listeners = set()
    def payload(self): return {"ready": True}
    def gpu_snapshot(self): return {"ok": True, "free_gb": 0.4}


class FakeSilero:
    def load(self): pass
    def reset(self): pass
    def prob(self, frame): return 0.0


async def _until(cond, timeout=15.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return False


async def _turn_done(s, timeout=15.0):
    await asyncio.sleep(0.01)
    if s.turn is not None and s.turn.task is not None:
        await asyncio.wait_for(s.turn.task, timeout)


async def test_session(tmp: Path):
    print("[session]")
    from ora import audio as A
    from ora import memory
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.A7_ENABLED = False
    config.IMAGE_ENABLED = False
    config.FIRST_CHUNK_MIN_CHARS, config.LATER_CHUNK_MIN_CHARS = 8, 60
    loop = asyncio.get_running_loop()
    order = []
    e = Eng()
    e.vad, e.stt, e.health, e.sessions = FakeSilero(), FakeStt(), FakeHealth(), {}
    e.llm = FakeLlm(order, think="I should write a tiny script. " * 30)
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    real_park = e.tts.park
    async def park(on=True, timeout=60.0, **kw):
        order.append("park" if on else "unpark")
        return await real_park(on, timeout)
    e.tts.park = park
    e.work = workmode.WorkMode(e)

    ws = FakeWS()
    s = Session(ws, e, "t")
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    await s.hello()
    ok(ws.of("hello")[-1].get("work") == {"on": False, "busy": False, "model": "", "since": None}, "hello carries work state")
    await s.set_mic(True)

    # 1. "work mode" → spoken line, then the swap
    await s.handle_text("Work mode.")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"] == "Switching to work mode.", "ORA says it's switching (voice still up)")
    ok(await _until(lambda: e.work.active), "work mode active")
    ok(order.index("park") < order.index("load:qwen/qwen3.6-35b-a3b@16384"), f"voice parked before the big model loads ({order})")
    phases = [m.get("phase") for m in ws.of("work_mode")]
    ok(phases[:2] == ["switching", "on"], f"UI told: {phases}")
    ok(ws.of("work_mode")[-1]["model"] == "qwen/qwen3.6-35b-a3b", "UI gets the model name")
    voice_hist = list(s.history)

    # 2. a work question → text reply, no voice, own history
    ws.json.clear(); ws.bin.clear(); order.clear()
    await s.handle_text("write hello world in python")
    await _turn_done(s, 20)
    reply = ws.of("reply")[-1]
    ok(reply.get("work") is True and "```python" in reply["text"], f"work reply flagged, markdown kept: {reply['text'][:40]!r}")
    ok(any(m["type"] == "work_think" for m in ws.json), "thinking progress shown")
    ok(not any(m["type"] == "token" and "should write" in m["text"] for m in ws.json), "reasoning never streamed as reply text")
    audio = [b for b in ws.bin if A.unpack(b)[2] != A.KIND_END]
    ok(audio == [], f"no audio for a work reply ({len(audio)} frames)")
    ok(order == ["chat:qwen/qwen3.6-35b-a3b"], f"answered by the work model ({order})")
    ok(e.llm.last_messages[0]["content"] == config.WORK_SYSTEM_PROMPT, "work system prompt used")
    ok(len(s.work_history) == 2 and s.history == voice_hist, "work history grows, voice history untouched")
    met = ws.of("metrics")[-1]
    ok(met.get("work") is True and met["first_audio_ms"] is None, "metrics marked work, no first audio")
    ok(not any(m["type"] == "notice" and "GPU memory is nearly full" in m.get("text", "") for m in ws.json),
       "no 'GPU nearly full' nag in work mode (0.4 GB free is expected)")

    # 3. talking during a streaming work reply doesn't cut it; "stop" does
    e.llm.reply = "x" * 600
    ws.json.clear()
    await s.handle_text("explain decorators")
    await asyncio.sleep(0.05)
    tid = s.turn.id
    s._on_speech_start(6)
    e.stt = FakeStt("hmm let me see")
    s._on_utterance(np.zeros(8000, np.float32))
    await asyncio.sleep(0.1)
    ok(s.turn is not None and s.turn.id == tid and not s.turn.cancelled, "speech + chatter don't cancel the work reply")
    ok(any("Still answering" in m.get("text", "") for m in ws.of("notice")), "told how to stop it")
    e.stt = FakeStt("stop")
    s._on_utterance(np.zeros(8000, np.float32))
    ok(await _until(lambda: s.turn is None), "'stop' cuts the work reply")
    ok(s.work_history[-1]["content"].endswith("[cut off]"), "cut reply kept, marked, history stays paired")
    e.llm.reply = "Short answer."

    # 4. "work mode" again → no-op notice
    ws.json.clear()
    await s.handle_text("work mode")
    await _turn_done(s)
    ok(any("Already in work mode" in m.get("text", "") for m in ws.of("notice")), "already-in notice")

    # 5. "voice mode" → swap back, then ORA speaks
    ws.json.clear(); order.clear()
    await s.handle_text("voice mode")
    ok(await _until(lambda: not e.work.active and not e.work.busy), "work mode off")
    ok(await _until(lambda: any(m["type"] == "reply" and m["text"] == "Voice mode. I'm back." for m in ws.json)), "ORA says it's back")
    await _turn_done(s)
    ok(order[:3] == ["unload:qwen/qwen3.6-35b-a3b", "unpark", "reload:qwen/qwen3.5-9b"], f"swap back order ({order})")
    ok(e.llm.pin == "" and e.llm.model() == "qwen/qwen3.5-9b", "live brain is the model again")
    ok(any(b for b in ws.bin if A.unpack(b)[2] != A.KIND_END), "voice audio flows again")

    # 6. a normal voice question uses the live brain + voice history
    ws.json.clear(); order.clear()
    e.llm.reply = "It's sunny and warm today."
    await s.handle_text("how's the weather")
    await _turn_done(s)
    ok(order and order[0] == "chat:qwen/qwen3.5-9b", f"voice turn on the live brain ({order})")
    ok(not ws.of("reply")[-1].get("work"), "voice reply not flagged work")

    # 7. memory: work turns archived but never seeded into the voice brain
    lines = [json.loads(x) for x in memory._paths()["current"].read_text(encoding="utf-8").splitlines()]
    ok(any(r.get("mode") == "work" and "```python" in r["assistant"] for r in lines), "work exchange archived with mode=work")
    memory.end_session() if hasattr(memory, "end_session") else None
    seeded = memory.seed_history(10)
    ok(not any("```" in m["content"] for m in seeded), "seed_history skips work replies")

    # 8. "voice mode" while already in voice mode
    ws.json.clear()
    await s.handle_text("voice mode")
    await _turn_done(s)
    ok(ws.of("reply")[-1]["text"] == "I'm already in voice mode.", "already in voice mode")

    # 8b. the UI switch: on → work mode, same-state click is a quiet no-op, off → voice
    ws.json.clear(); order.clear()
    await s.set_work(True)
    ok(await _until(lambda: e.work.active), "UI switch on → work mode")
    await _turn_done(s)
    ws.json.clear()
    await s.set_work(True)
    ok(ws.of("work_mode")[-1].get("quiet") and ws.of("work_mode")[-1]["on"] is True, "switch already on → state echoed, nothing reloaded")
    await s.set_work(False)
    ok(await _until(lambda: not e.work.active and not e.work.busy), "UI switch off → voice mode")
    ok(await _until(lambda: any(m["type"] == "reply" and m["text"] == "Voice mode. I'm back." for m in ws.json)), "ORA speaks after the UI switch")
    await _turn_done(s)

    # 9. failed switch → spoken, still voice mode
    ws.json.clear(); order.clear()
    e.llm.load_ok = False
    await s.handle_text("switch to work mode")
    ok(await _until(lambda: any(m["type"] == "reply" and ("staying in voice mode" in m["text"] or "going back to voice mode" in m["text"])
                                for m in ws.json), 20),
       "failure spoken (A15.1: before the rollback when ORA is quiet, else after it)")
    ok(await _until(lambda: ws.of("work_mode") and ws.of("work_mode")[-1]["phase"] == "failed"), "UI told it failed")
    ok(not e.work.active and "unpark" in order, f"rolled back ({order})")
    await _turn_done(s)

    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


# ----------------------------------------------------------------- watchdog
async def test_watchdog():
    print("[watchdog hold]")
    from ora import watchdog as W
    order = []
    e = Eng(); e.llm, e.tts, e.sessions, e.health = FakeLlm(order), FakeTts(order), {}, None
    e.work = workmode.WorkMode(e)
    wd = W.Watchdog(e)
    hot = {"ts": time.time(), "server_rss": 1, "server_handles": 1, "server_threads": 1, "worker_pid": None,
           "worker_rss": int(9 * 1024 ** 3), "worker_handles": 1, "worker_threads": 1, "worker_vram": None, "gpu_free_gb": 0.2}
    wd.sample = lambda: dict(hot)
    W.logmod.jsonl = lambda *a, **k: None
    await wd.tick()
    ok(any(f["key"] == "worker_rss" for f in wd.findings) and wd.pending, "voice mode: ceilings found, recycle pending")
    wd.findings, wd.pending = [], []
    await e.work.enter()
    await wd.tick()
    ok(wd.findings == [] and wd.pending == [], "work mode: no findings, no recycle (parked voice + big model expected)")


async def main():
    test_parse()
    test_pick()
    test_think()
    await test_stream_reasoning()
    await test_workmode_unit()
    with tempfile.TemporaryDirectory() as d:
        await test_session(Path(d))
    await test_watchdog()
    print(f"\n{PASSED} passed, {FAILED} failed")
    return FAILED


if __name__ == "__main__":
    sys.exit(1 if asyncio.run(main()) else 0)
