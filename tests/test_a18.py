"""
A18 headless tests — run with `python tests/test_a18.py`.

R0: ora/ollama.py ensure_running (already up / started / exe missing /
auto-start off / not this PC / serve exits / never answers), find_exe order,
serve env; tools/ollama_check.py end to end against a fake Ollama + fake
LM Studio (httpx MockTransport): every /api/chat body carries think:false,
keep_alive -1 and num_ctx; the picture rides as `images`; json_schema goes as
`format`; the gate lines; LM Studio gets back what it had; Ollama ends empty;
the 35B loads with WORK_CONTEXT and is tried with think on. Plus: thinking on
Ollama fails the gate, and no LM Studio means no speed verdict.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import httpx  # noqa: E402

from ora import config, ollama  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


# ======================================================= ensure_running ====
class FakeProc:
    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


def ver_client(answers):
    """answers: list of bools consumed per /api/version call (last one repeats)."""
    seq = list(answers)

    def h(req):
        up = seq.pop(0) if len(seq) > 1 else seq[0]
        if up:
            return httpx.Response(200, json={"version": "0.13.0"})
        raise httpx.ConnectError("refused", request=req)
    return httpx.Client(transport=httpx.MockTransport(h))


print("ensure_running")
saved = {k: getattr(config, k) for k in ("OLLAMA_URL", "OLLAMA_AUTOSTART", "OLLAMA_EXE", "OLLAMA_START_TIMEOUT_S")}
tmp = Path(tempfile.mkdtemp())
exe = tmp / "ollama.exe"
exe.write_bytes(b"")
config.OLLAMA_EXE = str(exe)
calls = []


def popen(args, **kw):
    calls.append((args, kw))
    return FakeProc()


r = ollama.ensure_running(client=ver_client([True]), popen=popen)
ok(r["ok"] and r["running_before"] and not r["started"] and not calls, "already running → left alone, nothing started")

calls.clear()
r = ollama.ensure_running(client=ver_client([False, False, False, True]), popen=popen, sleep=lambda s: None, timeout=5)
ok(r["ok"] and r["started"] and r["version"] == "0.13.0", "not running → started, answers")
ok(calls and calls[0][0] == [str(exe), "serve"], "runs `<exe> serve`")
kw = calls[0][1] if calls else {}
env = kw.get("env") or {}
ok(env.get("OLLAMA_FLASH_ATTENTION") == "1" and env.get("OLLAMA_NUM_PARALLEL") == "2"
   and env.get("OLLAMA_KEEP_ALIVE") == "-1", "serve env: flash attention, 2 slots, keep alive forever")
ok("OLLAMA_HOST" not in env or env["OLLAMA_HOST"] == __import__("os").environ.get("OLLAMA_HOST"),
   "default port → OLLAMA_HOST untouched")
if sys.platform == "win32":
    ok(kw.get("creationflags") == ollama.CREATE_NO_WINDOW | ollama.CREATE_NEW_PROCESS_GROUP, "hidden + own process group")
else:
    ok(kw.get("start_new_session") is True, "detached (own session)")
ok(kw.get("stdin") is not None and kw.get("stderr") is not None, "no console handles inherited")

calls.clear()
r = ollama.ensure_running(client=ver_client([False]), popen=lambda a, **k: FakeProc(1), sleep=lambda s: None, timeout=5)
ok(not r["ok"] and "exited (code 1)" in r["error"], "serve exits → says so")

r = ollama.ensure_running(client=ver_client([False]), popen=popen, sleep=lambda s: None, timeout=0.05)
ok(not r["ok"] and "didn't answer within" in r["error"], "never answers → gives up at the timeout")

config.OLLAMA_AUTOSTART = False
calls.clear()
r = ollama.ensure_running(client=ver_client([False]), popen=popen)
ok(not r["ok"] and not calls and "switched off" in r["error"], "auto-start off → no start")
config.OLLAMA_AUTOSTART = True

config.OLLAMA_URL = "http://192.168.1.50:11434"
r = ollama.ensure_running(client=ver_client([False]), popen=popen)
ok(not r["ok"] and not calls and "not this PC" in r["error"], "remote URL → never starts a local one")
config.OLLAMA_URL = "http://localhost:11500"
ok(ollama.serve_env().get("OLLAMA_HOST") == "localhost:11500", "non-default port → OLLAMA_HOST set")
config.OLLAMA_URL = saved["OLLAMA_URL"]

config.OLLAMA_EXE = str(tmp / "nope.exe")
import shutil as _sh  # noqa: E402
_which = _sh.which
_sh.which = lambda name: None
import os as _os  # noqa: E402
_la = _os.environ.get("LOCALAPPDATA")
_os.environ["LOCALAPPDATA"] = str(tmp / "empty")
r = ollama.ensure_running(client=ver_client([False]), popen=popen)
ok(not r["ok"] and "couldn't find ollama.exe" in r["error"], "no exe anywhere → clear message")
lad = tmp / "la" / "Programs" / "Ollama"
lad.mkdir(parents=True)
(lad / "ollama.exe").write_bytes(b"")
_os.environ["LOCALAPPDATA"] = str(tmp / "la")
ok(ollama.find_exe() == lad / "ollama.exe", "find_exe: bad custom path → %LOCALAPPDATA%\\Programs\\Ollama")
_sh.which = lambda name: str(tmp / "onpath.exe")
ok(ollama.find_exe() == tmp / "onpath.exe", "find_exe: PATH before LOCALAPPDATA")
config.OLLAMA_EXE = str(exe)
ok(ollama.find_exe() == exe, "find_exe: custom path first")
_sh.which = _which
if _la is None:
    _os.environ.pop("LOCALAPPDATA", None)
else:
    _os.environ["LOCALAPPDATA"] = _la
for k, v in saved.items():
    setattr(config, k, v)


# ============================================================ fake servers ====
class World:
    def __init__(self, *, lms=True, ol_thinks=False, lms_loaded=("qwen/qwen3.5-9b",), card_answer="LANTERN, blue",
                 lms_keys=("qwen/qwen3.5-9b", "qwen/qwen2.5-coder-14b"), ol_delay=0.0):
        self.lms = lms
        self.lms_keys = lms_keys
        self.ol_delay = ol_delay
        self.ol_thinks = ol_thinks
        self.card_answer = card_answer
        self.lms_loaded = {m: {"id": f"{m}:1", "ctx": 32768} for m in lms_loaded}
        self.lms_loads = []
        self.ol_ps: dict[str, int] = {"qwen2.5:7b": 1}           # something stray already loaded
        self.ol_loads = []
        self.chat_bodies = []

    # ---- Ollama
    def ollama(self, req):
        p, body = req.url.path, (json.loads(req.content) if req.content else {})
        if p == "/api/version":
            return httpx.Response(200, json={"version": "0.13.0"})
        if p == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b", "size": 6.6e9},
                                                        {"name": "qwen3.6:35b", "size": 24e9},
                                                        {"name": "qwen2.5:7b", "size": 4.7e9}]})
        if p == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision", "tools", "thinking"],
                                             "details": {"parameter_size": "9.7B", "quantization_level": "Q4_K_M"},
                                             "model_info": {"qwen35.context_length": 262144}})
        if p == "/api/ps":
            return httpx.Response(200, json={"models": [
                {"name": n, "model": n, "size": int(24e9 if "35b" in n else 7e9),
                 "size_vram": int(14e9 if "35b" in n else 7e9)} for n in self.ol_ps]})
        if p == "/api/generate":
            if body.get("keep_alive") == 0:
                self.ol_ps.pop(body["model"], None)
            else:
                self.ol_loads.append(body)
                self.ol_ps[body["model"]] = 1
            return httpx.Response(200, json={"model": body["model"], "done": True, "load_duration": 4_000_000_000})
        if p == "/api/chat":
            if self.ol_delay:
                __import__("time").sleep(self.ol_delay)
            self.chat_bodies.append(body)
            last = body["messages"][-1]
            chunks = []
            if body.get("think") or self.ol_thinks:
                chunks.append({"message": {"role": "assistant", "content": "", "thinking": "let me think"}, "done": False})
            if body.get("tools") and "Cowboys" in last.get("content", ""):
                chunks.append({"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "ask_claude", "arguments": {"question": "Cowboys score last night"}}}]},
                    "done": False})
            elif body.get("format"):
                chunks.append({"message": {"role": "assistant", "content": json.dumps(
                    {"title": "Tire rotation", "summary": "s", "topics": [], "decisions": [], "open_threads": [],
                     "learned": []})}, "done": False})
            elif last.get("images"):
                chunks.append({"message": {"role": "assistant", "content": self.card_answer}, "done": False})
            elif "Fibonacci" in last.get("content", ""):
                chunks.append({"message": {"role": "assistant", "content": "def fib(n):\n    ..."}, "done": False})
            else:
                for w in ("Doing ", "well, ", "thanks."):
                    chunks.append({"message": {"role": "assistant", "content": w}, "done": False})
            chunks.append({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                           "prompt_eval_count": 2100, "eval_count": 30, "eval_duration": 300_000_000,
                           "load_duration": 1_000_000})
            return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode() + b"\n")
        return httpx.Response(404)

    # ---- LM Studio
    def lmstudio(self, req):
        if not self.lms:
            raise httpx.ConnectError("refused", request=req)
        p, body = req.url.path, (json.loads(req.content) if req.content else {})
        if p == "/api/v1/models":
            ms = list(self.lms_keys)
            return httpx.Response(200, json={"models": [
                {"key": m, "type": "vlm" if "3.5" in m else "llm",
                 "loaded_instances": ([{"id": self.lms_loaded[m]["id"], "config": {"context_length": self.lms_loaded[m]["ctx"]}}]
                                      if m in self.lms_loaded else [])} for m in ms]})
        if p == "/api/v1/models/unload":
            self.lms_loaded = {k: v for k, v in self.lms_loaded.items() if v["id"] != body["instance_id"]}
            return httpx.Response(200, json={})
        if p == "/api/v1/models/load":
            self.lms_loads.append(body)
            self.lms_loaded[body["model"]] = {"id": f"{body['model']}:x", "ctx": body.get("context_length")}
            return httpx.Response(200, json={})
        if p == "/v1/chat/completions":
            msgs = body["messages"]
            last = msgs[-1]["content"]
            out = []
            if body.get("tools") and isinstance(last, str) and "Cowboys" in last:
                out.append({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                    "name": "ask_claude", "arguments": '{"question": "Cowboys score"}'}}]}}]})
            elif body.get("response_format"):
                out.append({"choices": [{"delta": {"content": json.dumps(
                    {"title": "t", "summary": "s", "topics": [], "decisions": [], "open_threads": [], "learned": []})}}]})
            elif isinstance(last, list):
                out.append({"choices": [{"delta": {"content": "LANTERN, blue"}}]})
            else:
                out.append({"choices": [{"delta": {"content": "Doing well."}}]})
            out.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            out.append({"choices": [], "usage": {"prompt_tokens": 2400, "completion_tokens": 20}})
            txt = "".join(f"data: {json.dumps(o)}\n\n" for o in out) + "data: [DONE]\n\n"
            return httpx.Response(200, content=txt.encode())
        return httpx.Response(404)

    def handler(self, req):
        port = req.url.port
        if port == 11434:
            return self.ollama(req)
        if port == 1234:
            return self.lmstudio(req)
        raise httpx.ConnectError("ORA closed", request=req)


import ollama_check as oc  # noqa: E402

_RealClient = httpx.Client


def run_check(world: World, *args, turns: Path | None = None) -> tuple[int, str]:
    oc.TURNS = turns or Path(tempfile.mkdtemp()) / "none.jsonl"
    tr = httpx.MockTransport(world.handler)
    oc.httpx.Client = lambda *a, **k: _RealClient(transport=tr, **{x: y for x, y in k.items() if x != "transport"})
    oc.PIC_DIR = Path(tempfile.mkdtemp())
    oc._lines.clear()
    old_argv = sys.argv
    sys.argv = ["ollama_check.py", *args]
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            code = oc.main()
    finally:
        sys.argv = old_argv
        oc.httpx.Client = _RealClient
    return code, "\n".join(oc._lines)


print("ollama_check — happy path")
w = World()
code, out = run_check(w, "--rounds", "1")
live = [b for b in w.chat_bodies if b["model"] == "qwen3.5:9b"]
ok(code == 0 and "R0 PASSED" in out, f"exit 0, R0 PASSED (code {code})")
ok(len(live) >= 10, f"9B chat calls made ({len(live)})")
ok(all(b.get("think") is False for b in live), "every 9B body: think false")
ok(all(b.get("keep_alive") == -1 for b in w.chat_bodies), "every body: keep_alive -1")
ok(all(b["options"]["num_ctx"] == config.OLLAMA_CTX for b in live), "every 9B body: num_ctx = OLLAMA_CTX")
ok(all(b["options"]["num_predict"] > 0 and "temperature" in b["options"] for b in w.chat_bodies),
   "max_tokens → num_predict, temperature in options")
ok(any(b["messages"][-1].get("images") for b in live), "picture rides as messages[-1].images")
ok(any(isinstance(b.get("format"), dict) and b["format"].get("required") for b in live), "json_schema → format: <schema>")
ok(any(b.get("tools") and b["tools"][0]["function"]["name"] == "ask_claude" for b in live), "ask_claude tool passed as-is")
sys_msgs = [b["messages"][0] for b in live if b["messages"][0]["role"] == "system"]
ok(any("ask_claude" in m["content"] for m in sys_msgs), "ORA system prompt + tool hint used")
ok("PASS  first token p50" in out, "speed gate judged")
ok("PASS  thinking off" in out and "PASS  picture" in out, "thinking + picture gates PASS")
ok("tools: Ollama OK" in out and "json_schema: Ollama OK" in out, "tool + json smoke OK")
ok("unloaded what Ollama had loaded: qwen2.5:7b" in out, "stray Ollama model unloaded first")
work = [b for b in w.ol_loads if b["model"] == "qwen3.6:35b"]
ok(work and work[0]["options"]["num_ctx"] == config.WORK_CONTEXT, "35B loaded with WORK_CONTEXT")
wb = [b for b in w.chat_bodies if b["model"] == "qwen3.6:35b"]
ok([b.get("think") for b in wb] == [False, True], "35B tried think off, then on")
ok("58 % on GPU" in out or "(58 %)" in out, "35B GPU share from /api/ps")
ok(not w.ol_ps, "Ollama ends with nothing loaded")
ok(set(w.lms_loaded) == {"qwen/qwen3.5-9b"}, "LM Studio gets its model back")
ok(w.lms_loads and w.lms_loads[-1].get("context_length") == 32768, "… with the context it had")
ok(w.lms_loads[0].get("context_length") == config.OLLAMA_CTX, "LM Studio test load uses the same ctx as Ollama")

print("ollama_check — failures")
w = World(ol_thinks=True)
code, out = run_check(w, "--rounds", "1", "--no-work")
ok(code == 1 and "FAIL  thinking off" in out, "thinking on Ollama → gate FAIL")
ok(not any(b["model"] == "qwen3.6:35b" for b in w.chat_bodies) and not w.ol_ps, "--no-work: no 35B, nothing left loaded")

w = World(card_answer="LANTERN, green")
code, out = run_check(w, "--rounds", "1", "--no-work")
ok(code == 1 and "FAIL  picture" in out, "wrong picture answer → gate FAIL")

w = World(lms=False)
code, out = run_check(w, "--rounds", "1", "--no-work")
ok(code == 1 and "can't judge the speed gate" in out and "LM Studio isn't running" in out,
   "no LM Studio → no speed verdict, says so")

w = World(lms_loaded=())
code, out = run_check(w, "--rounds", "1", "--no-work")
ok("had nothing loaded → loaded qwen/qwen3.5-9b" in out and "qwen/qwen3.5-9b" in w.lms_loaded,
   "LM Studio had nothing → leaves the 9B loaded for ORA")


print("ollama_check — LM Studio without the 9B → history baseline")
th = Path(tempfile.mkdtemp()) / "turns.jsonl"
rows = [{"t": "2026-10-11 12:00:00", "llm": "qwen/qwen3.5-9b", "ttft_ms": 9000}] * 30           # before the fix: ignored
rows += [{"t": "2026-10-29 12:00:00", "llm": "qwen/qwen3.5-9b", "ttft_ms": 236}] * 30
rows += [{"t": "2026-11-13 14:40:00", "llm": "qwen/qwen3.5-9b", "ttft_ms": 1}] * 5              # broken run: ignored
rows += [{"t": "2026-10-30 12:00:00", "llm": "llama-3.1-8b", "ttft_ms": 5000}] * 30            # other model: ignored
th.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
h = oc.lms_history(th)
ok(h == {"p50": 236, "n": 30, "last": "2026-10-29"}, f"history: since the thinking fix, 9B only, no 1 ms rows ({h})")
ok(oc.lms_history(Path(tempfile.mkdtemp()) / "x.jsonl") is None, "no turns file → None")
w = World(lms_keys=(), lms_loaded=())
code, out = run_check(w, "--rounds", "1", "--no-work", turns=th)
ok(code == 0 and "PASS  first token p50" in out and "236 ms (30 turns" in out, "fast Ollama vs history → PASS")
ok("LM Studio has no qwen3.5-9b (it lists: nothing)" in out, "says what LM Studio lists")
ok("new connection via localhost" in out and "new connection via 127.0.0.1" in out, "connection diagnostic printed")
ok("ORA will use http://127.0.0.1:11434" in out, "default URL is 127.0.0.1 (no IPv6 fallback)")
th2 = Path(tempfile.mkdtemp()) / "turns.jsonl"
th2.write_text("\n".join(json.dumps({"t": "2026-10-29 12:00:00", "llm": "qwen/qwen3.5-9b", "ttft_ms": 100}) for _ in range(25)),
               encoding="utf-8")
code, out = run_check(World(lms_keys=(), lms_loaded=(), ol_delay=0.2), "--rounds", "1", "--no-work", turns=th2)
ok(code == 1 and "FAIL  first token p50" in out and "kill criterion" in out, "slow Ollama vs history → FAIL")


def ora_up(req):
    if req.url.port == config.PORT:
        return httpx.Response(200, text="ORA")
    return World().handler(req)


class Up(World):
    def handler(self, req):
        return ora_up(req)


code, out = run_check(Up(), "--no-work")
ok(code == 2 and "close it" in out, "ORA running → refuses, asks to close it")


# ================================================================= R1 ======
# ora/ollama.py Ollama backend + llm.Brain against the same fake servers.
print("\nR1 — Ollama backend + Brain")
import asyncio  # noqa: E402
import time as _time  # noqa: E402
from ora import llm as llm_mod, settings  # noqa: E402
from ora.llm import Brain, BrainDown, LmStudio  # noqa: E402

msgs = ollama.to_native([
    {"role": "system", "content": "sys"},
    {"role": "user", "content": [{"type": "text", "text": "what is this"},
                                 {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]},
    {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "ask_claude", "arguments": '{"q": 1}'}}]},
])
ok(msgs[1] == {"role": "user", "content": "what is this", "images": ["QUJD"]}, "content parts → content + bare base64 images")
ok(msgs[2]["tool_calls"][0]["function"]["arguments"] == {"q": 1} and msgs[2]["content"] == "", "tool-call arguments string → object")
ok(ollama.to_format({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}) == {"type": "object"}
   and ollama.to_format({"type": "json_object"}) == "json" and ollama.to_format(None) is None, "response_format → format")


class R1World(World):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.requests = []
        self.down = False
        self.ps_ctx = {}

    def ollama(self, req):
        self.requests.append(req.url.path)
        if self.down:
            raise httpx.ConnectError("refused", request=req)
        body = json.loads(req.content) if req.content else {}
        if req.url.path in ("/api/chat", "/api/generate", "/api/show") and body.get("model") not in (
                "qwen3.5:9b", "qwen3.6:35b", "qwen2.5:7b") and body.get("keep_alive") != 0:
            return httpx.Response(404, json={"error": f"model '{body.get('model')}' not found"})
        if req.url.path == "/api/ps" and self.ps_ctx:
            r = super().ollama(req)
            j = r.json()
            for m in j["models"]:
                if m["name"] in self.ps_ctx:
                    m["context_length"] = self.ps_ctx[m["name"]]
            return httpx.Response(200, json=j)
        if req.url.path == "/api/chat" and not body.get("stream", True):
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "<think>x</think>OK done"},
                                             "done": True, "done_reason": "length", "prompt_eval_count": 50,
                                             "eval_count": 3, "eval_duration": 30_000_000})
        return super().ollama(req)

    def lmstudio(self, req):
        if req.url.path == "/api/v0/models" and self.lms:
            return httpx.Response(200, json={"data": [
                {"id": m, "type": "vlm" if "3.5" in m else "llm", "state": "loaded" if m in self.lms_loaded else "not-loaded"}
                for m in self.lms_keys]})
        return super().lmstudio(req)


def make(world, ensure=None):
    tr = httpx.MockTransport(world.handler)
    ens = ensure or (lambda: {"ok": True, "running_before": True, "started": False, "version": "0.13.0", "ms": 1.0})
    ol = ollama.Ollama(transport=tr, ensure_fn=ens)
    lms = LmStudio()
    lms._client = httpx.AsyncClient(base_url=config.LLM_BASE_URL, transport=tr)
    return Brain(lmstudio=lms, ollama=ol), ol, lms


async def collect(gen):
    return [ev async for ev in gen]


async def r1():
    saved_cfg = {k: getattr(config, k) for k in ("LLM_BACKEND", "OLLAMA_MODEL", "WORK_THINK", "OLLAMA_URL", "LLM_BASE_URL")}
    config.OLLAMA_URL = "http://127.0.0.1:11434"
    config.LLM_BASE_URL = "http://localhost:1234/v1"
    config.LLM_BACKEND = "ollama"
    config.OLLAMA_MODEL = ""

    # ---- boot: ensure → probe → warm the 9B; the stray model stays
    w = R1World()
    brain, ol, lms = make(w)
    ok(brain.serving == "ollama" and brain.name() == "Ollama" and brain.active is ol, "Brain serves Ollama by default")
    b = await brain.start("boot")
    ok(b["ensure"]["ok"] and b["probe"]["ok"] and b["warm"]["ok"] and not b["warm"]["already"], "boot: ensure → probe → warm")
    ok(brain.model() == "qwen3.5:9b", f"picks qwen3.5:9b over the stray loaded qwen2.5:7b ({brain.model()})")
    ok(w.ol_loads and w.ol_loads[-1] == {"model": "qwen3.5:9b", "keep_alive": -1, "options": {"num_ctx": 8192}},
       f"warm = /api/generate keep_alive -1, num_ctx 8192 ({w.ol_loads[-1] if w.ol_loads else None})")
    ok("qwen2.5:7b" in w.ol_ps, "his other loaded model is left alone at boot")
    st = await brain.probe()
    ok(st["backend"] == "Ollama" and st["backend_key"] == "ollama" and st["model_type"] == "vlm", "probe: backend + vision caps → vlm")
    ok(st["extra"] == ["qwen2.5:7b"] and "Ollama also has qwen2.5:7b loaded" in st["warning"], "extra loaded model warned")
    n = len(w.ol_loads)
    b2 = await ol.warm()
    ok(b2["ok"] and b2["already"] and len(w.ol_loads) == n, "warm again → already loaded, no second load")

    # ---- a turn: native /api/chat body, events, usage, finish
    meta = {}
    evs = await collect(brain.stream_events([{"role": "system", "content": "s"}, {"role": "user", "content": "how are you"}],
                                            max_tokens=120, temperature=0.3, meta=meta))
    body = w.chat_bodies[-1]
    ok(body["keep_alive"] == -1 and body["options"] == {"num_ctx": 8192, "num_predict": 120, "temperature": 0.3}
       and body["think"] is False and body["stream"] is True, f"chat body: keep_alive -1, num_ctx, num_predict, think false ({body.get('options')})")
    ok("".join(e[1] for e in evs if e[0] == "text") == "Doing well, thanks.", "text events")
    ok(meta["finish_reason"] == "stop" and brain.reasoning_chars == 0, "finish_reason stop, no thinking")
    ok(brain.last_usage == {"prompt_tok": 2100, "out_tok": 30, "tps": 100.0, "load_ms": 1}, f"usage ({brain.last_usage})")
    ok(brain.last_used > _time.time() - 5, "last_used updated (keep-warm clock)")

    # tools
    meta = {}
    evs = await collect(brain.stream_events([{"role": "user", "content": "Cowboys score?"}],
                                            tools=[{"type": "function", "function": {"name": "ask_claude"}}], meta=meta))
    ok([e[0] for e in evs] == ["tool_start", "tool"] and evs[1][1] == "ask_claude"
       and json.loads(evs[1][2]) == {"question": "Cowboys score last night"}, f"tool call → tool_start + tool json ({evs})")
    ok(meta["finish_reason"] == "tool_calls" and w.chat_bodies[-1]["tools"][0]["function"]["name"] == "ask_claude", "tools passed, finish tool_calls")

    # json schema (episodes) through stream_chat
    from ora import episodes
    raw = await episodes.ask(brain, [{"role": "user", "content": "summarize"}], 2000, 0.2, 10, response_format=episodes.schema(), meta={})
    ok(isinstance(w.chat_bodies[-1].get("format"), dict) and w.chat_bodies[-1]["format"]["type"] == "object"
       and json.loads(raw)["title"] == "Tire rotation", "json_schema → format; episodes.ask works")

    # picture (A12)
    evs = await collect(brain.stream_events([{"role": "user", "content": [{"type": "text", "text": "what card"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}]))
    ok(w.chat_bodies[-1]["messages"][-1]["images"] == ["QUJD"] and "LANTERN" in "".join(e[1] for e in evs if e[0] == "text"),
       "picture rides as images; answer streamed")

    # complete(): one-shot, think stripped, finish
    meta = {}
    txt = await brain.complete([{"role": "user", "content": "x"}], max_tokens=5, meta=meta)
    ok(txt == "OK done" and meta["finish_reason"] == "length" and w.requests[-1] == "/api/chat",
       "complete(): non-streamed /api/chat, <think> stripped, finish_reason")

    # work model through the pin: its context + WORK_THINK, reasoning shown only when asked
    config.WORK_THINK = True
    brain.pin = "qwen3.6:35b"
    ok(ol.pin == "qwen3.6:35b" and brain.model() == "qwen3.6:35b", "Brain.pin sets the active backend's pin")
    evs = await collect(brain.stream_events([{"role": "user", "content": "Fibonacci"}], reasoning=True))
    body = w.chat_bodies[-1]
    ok(body["model"] == "qwen3.6:35b" and body["think"] is True and body["options"]["num_ctx"] == config.WORK_CONTEXT,
       "pinned work model: think = WORK_THINK, num_ctx = WORK_CONTEXT")
    ok(("think", "let me think") in evs and brain.reasoning_chars == len("let me think"), "reasoning=True yields think, counted")
    brain.pin = ""
    config.WORK_THINK = False

    # concurrent loads share one request
    w.ol_ps.pop("qwen3.6:35b", None)
    n = len(w.ol_loads)
    r_a, r_b = await asyncio.gather(ol.load("qwen3.6:35b", context_length=16384), ol.load("qwen3.6:35b", context_length=16384))
    ok(r_a["ok"] and r_b["ok"] and len(w.ol_loads) == n + 1, "two loads at once → one /api/generate")

    # unload_all (painting / work mode) parks: no re-warm; reload brings it back with its context
    un = await brain.unload_all()
    ok(un["ok"] and not w.ol_ps and {i["model"] for i in un["unloaded"]} == {"qwen3.5:9b", "qwen2.5:7b", "qwen3.6:35b"},
       f"unload_all empties Ollama ({un['unloaded']})")
    n = len(w.ol_loads)
    await brain.probe()
    await asyncio.sleep(0.05)
    ok(len(w.ol_loads) == n and ol.parked, "parked: health probe doesn't re-warm mid-paint")
    rr = await brain.reload([i for i in un["unloaded"] if i["model"] == "qwen3.5:9b"])
    ok(rr["ok"] and "qwen3.5:9b" in w.ol_ps and w.ol_loads[-1]["options"]["num_ctx"] == 8192 and not ol.parked,
       "reload brings the 9B back with its context, un-parks")

    # something else unloads the 9B → the next probe loads it again
    w.ol_ps.pop("qwen3.5:9b", None)
    n = len(w.ol_loads)
    await brain.probe()
    if ol._rewarm is not None:
        await ol._rewarm
    ok(len(w.ol_loads) == n + 1 and "qwen3.5:9b" in w.ol_ps, "9B unloaded behind ORA's back → probe re-warms it")

    # keep_warm on Ollama = presence check
    n = len(w.ol_loads)
    ms = await brain.keep_warm("sys")
    ok(ms is not None and len(w.ol_loads) == n, "keep_warm: loaded → no request beyond /api/ps")

    # model not pulled
    config.OLLAMA_MODEL = "nope:1b"
    st = await brain.probe()
    ok("ollama pull nope:1b" in st["warning"], "Model set to something not pulled → probe says pull it")
    try:
        await collect(brain.stream_events([{"role": "user", "content": "hi"}]))
        ok(False, "missing model raises")
    except RuntimeError as exc:
        ok("ollama pull nope:1b" in str(exc), f"missing model → 'ollama pull' in the error ({exc})")
    config.OLLAMA_MODEL = ""

    # ---- Ollama goes away mid-session → BrainDown at once, revive in background
    tries = []

    def ens_fail():
        tries.append(1)
        return {"ok": False, "error": "ORA couldn't find ollama.exe — install Ollama or set its program path"}
    ol._ensure_fn = ens_fail
    w.down = True
    t0 = _time.perf_counter()
    try:
        await collect(brain.stream_events([{"role": "user", "content": "hi"}]))
        ok(False, "down raises")
    except BrainDown:
        ok(True, "connection refused → BrainDown")
    await asyncio.sleep(0.05)
    if ol._revive is not None:
        await ol._revive
    ok(tries and "couldn't find ollama.exe" in brain.problem, "revive tried ensure_running; problem kept for the notice")
    n = len(w.requests)
    try:
        await collect(brain.stream_events([{"role": "user", "content": "hi"}]))
    except BrainDown:
        pass
    ok(len(w.requests) == n and _time.perf_counter() - t0 < 2.0, "known down → next turn fails at once, no request")
    st = await brain.probe()
    ok(not st["ok"] and st["backend"] == "Ollama" and "ollama.exe" in st["error"], "probe while down: ok false + why")
    # it comes back (he started it) → the probe clears it
    w.down = False
    st = await brain.probe()
    ok(st["ok"] and not ol.down, "Ollama back → probe clears down")
    ol._ensure_fn = lambda: {"ok": True, "running_before": True, "version": "0.13.0", "ms": 1.0}
    await ol.ensure()
    ok(brain.problem == "", "successful ensure clears the problem")

    # ---- boot with Ollama not startable → no warm, problem set
    w2 = R1World()
    w2.down = True
    brain2, ol2, _ = make(w2, ensure=ens_fail)
    b = await brain2.start("boot")
    ok(not b["ensure"]["ok"] and not b["probe"]["ok"] and b["warm"] is None and "ollama.exe" in brain2.problem,
       "boot: can't start Ollama → no warm, problem set, no hang")

    # ---- his launcher already loaded the 9B with a smaller context → ORA loads it with its own
    w4 = R1World()
    w4.ol_ps["qwen3.5:9b"] = 1
    w4.ps_ctx = {"qwen3.5:9b": 4096}
    b4, ol4, _ = make(w4)
    r = await b4.start("boot")
    ok(r["warm"]["ok"] and not r["warm"]["already"] and w4.ol_loads[-1]["options"]["num_ctx"] == 8192,
       "loaded elsewhere at 4096 ctx → reloaded at 8192 (else every turn would reload)")
    w4.ps_ctx = {"qwen3.5:9b": 8192}
    r = await ol4.warm()
    ok(r["already"], "loaded at 8192 → left as is")

    # ---- switch Ollama → LM Studio → Ollama, live
    w.ol_ps["qwen3.5:9b"] = 1
    w.ol_ps["qwen2.5:7b"] = 1
    w.lms_loaded = {}
    w.lms_keys = ("qwen/qwen3.5-9b", "text-embedding-nomic")
    config.LLM_BACKEND = "lmstudio"
    r = await brain.switch()
    ok(r["ok"] and r["from"] == "ollama" and r["to"] == "lmstudio" and brain.serving == "lmstudio" and brain.name() == "LM Studio",
       f"switch → LM Studio ({r.get('warm')})")
    ok("qwen3.5:9b" not in w.ol_ps and "qwen2.5:7b" in w.ol_ps and r["unloaded"] == ["qwen3.5:9b"],
       "Ollama's live model freed first, his other model left")
    ok(w.lms_loads and w.lms_loads[-1]["model"] == "qwen/qwen3.5-9b", "LM Studio had nothing loaded → its 9B loaded")
    evs = await collect(brain.stream_events([{"role": "user", "content": "hi"}]))
    ok("".join(e[1] for e in evs if e[0] == "text") == "Doing well.", "turns now go to LM Studio")
    config.LLM_BACKEND = "ollama"
    r = await brain.switch()
    ok(r["ok"] and brain.serving == "ollama" and not w.lms_loaded and "qwen3.5:9b" in w.ol_ps,
       "switch back → LM Studio unloaded, Ollama warmed")
    r = await brain.switch()
    ok(r.get("same"), "same backend → nothing to do")
    config.LLM_BACKEND = "bogus"
    ok(Brain.wanted() == "ollama", "unknown backend value → ollama")

    # ---- LM Studio path unchanged at boot (probe only, no load)
    config.LLM_BACKEND = "lmstudio"
    w3 = R1World()
    w3.lms_loaded = {}
    brain3, _, _ = make(w3)
    b = await brain3.start("boot")
    ok(brain3.serving == "lmstudio" and b["ensure"] is None and b["warm"] is None and not w3.lms_loads and not w3.ol_loads,
       "LM Studio at boot: probe only, Ollama untouched")

    for k, v in saved_cfg.items():
        setattr(config, k, v)


asyncio.run(r1())

# ---- settings rows
print("\nR1 — settings")
sch = {f["key"]: f for f in settings.schema_payload()["fields"]}
ok(sch["llm_backend"]["choices"] == ["ollama", "lmstudio"] and sch["llm_backend"]["section"] == "brain", "Brain › Backend row")
ok(sch["ollama_model"].get("backend") == "ollama" and sch["llm_model"].get("backend") == "lmstudio"
   and sch["work_think"].get("backend") == "ollama", "model rows tagged with their backend")
ok(all(k in sch for k in ("ollama_url", "ollama_ctx", "ollama_autostart", "ollama_exe", "ollama_work_model")), "Ollama rows present")
_save = settings.save
settings.save = lambda: None
b0 = config.LLM_BACKEND
a, eff = settings.apply({"llm_backend": "lmstudio"})
ok(a == {"llm_backend": "lmstudio"} and settings.E_BRAIN in eff and config.LLM_BACKEND == "lmstudio", "backend change → E_BRAIN effect")
a, eff = settings.apply({"llm_backend": "openai"})
ok(a == {} and config.LLM_BACKEND == "lmstudio", "unknown backend rejected")
a, eff = settings.apply({"ollama_ctx": 999999})
ok(config.OLLAMA_CTX == 32768 and settings.E_BRAIN in eff, "context clamped, reload effect")
a, eff = settings.apply({"ollama_url": "http://127.0.0.1:11500"})
ok(settings.E_LLM in eff, "Ollama URL → client rebuild")
settings.apply({"llm_backend": b0, "ollama_ctx": 8192, "ollama_url": "http://127.0.0.1:11434"})
settings.save = _save
ok(config.LLM_BACKEND == "ollama" and config.BRAIN_DOWN_LINE == "My brain isn't running.", "defaults: Ollama, brain-down line")


# ---- app: boot lines, Tune switch handler, work-mode block, context reload
print("\nR1 — app + session")
import types  # noqa: E402


class _Any:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return lambda *a, **k: (lambda f: f)
    def __call__(self, *a, **k): return self


_fa = types.ModuleType("fastapi"); _fa.FastAPI = _Any; _fa.Request = object; _fa.WebSocket = object
_fa.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
_fr = types.ModuleType("fastapi.responses"); _fr.FileResponse = object; _fr.JSONResponse = object
_fs = types.ModuleType("fastapi.staticfiles"); _fs.StaticFiles = _Any
for _k, _v in {"fastapi": _fa, "fastapi.responses": _fr, "fastapi.staticfiles": _fs}.items():
    try:
        __import__(_k)
    except Exception:
        sys.modules[_k] = _v
import logging  # noqa: E402
from ora import app as A  # noqa: E402
ok(isinstance(A.engines.llm, Brain), "engines.llm is the Brain")


class _H:
    async def refresh(self, **kw):
        return {}


class _Cap(logging.Handler):
    def __init__(self):
        super().__init__(); self.lines = []
    def emit(self, rec):
        self.lines.append(rec.getMessage())


async def app_part():
    saved_cfg = {k: getattr(config, k) for k in ("LLM_BACKEND", "OLLAMA_CTX", "OLLAMA_URL", "LLM_BASE_URL")}
    config.OLLAMA_URL, config.LLM_BASE_URL, config.LLM_BACKEND = "http://127.0.0.1:11434", "http://localhost:1234/v1", "ollama"
    _sv = settings.save
    settings.save = lambda: None
    w = R1World()
    w.lms_loaded = {}
    brain, ol, lms = make(w)
    A.engines.llm, A.engines.health, A.engines.studio = brain, _H(), None
    A.engines.work.active = A.engines.work.busy = False
    cap = _Cap(); logging.getLogger("ora.app").addHandler(cap); logging.getLogger("ora.app").setLevel(logging.INFO)
    b = await brain.start("boot")
    A._log_brain_boot(b)
    ok(any("LLM: Ollama v0.13.0 already running" in x for x in cap.lines)
       and any("LLM: using qwen3.5:9b on Ollama (vlm, ctx 8192) — loaded in" in x for x in cap.lines), f"boot log lines ({cap.lines[-3:]})")
    cap.lines.clear()
    A._log_brain_boot({"backend": "ollama", "ensure": {"ok": False, "error": "ORA couldn't find ollama.exe"}})
    ok(any("couldn't find ollama.exe" in x and "My brain isn't running." in x for x in cap.lines), "boot: start failure logged with the spoken line")

    said = []
    async def notice(text, level="info"):
        said.append((level, text))
    a, eff = settings.apply({"llm_backend": "lmstudio"})
    await A._after_settings(None, a, eff) if False else await A._brain_changed(a, notice)
    ok(brain.serving == "lmstudio" and said[0][1].startswith("Switching the brain to LM Studio — freeing Ollama first")
       and "Brain on LM Studio: qwen/qwen3.5-9b ready (loaded in" in said[-1][1], f"Tune switch → notices ({said})")
    said.clear()
    A.engines.work.active = True
    a, eff = settings.apply({"llm_backend": "ollama"})
    await A._brain_changed(a, notice)
    ok(brain.serving == "lmstudio" and config.LLM_BACKEND == "lmstudio" and said and said[-1][0] == "warn"
       and "work mode is on" in said[-1][1], "work mode on → switch refused, setting put back")
    A.engines.work.active = False
    said.clear()
    a, eff = settings.apply({"llm_backend": "ollama"})
    await A._brain_changed(a, notice)
    ok(brain.serving == "ollama" and "qwen3.5:9b" in w.ol_ps and not w.lms_loaded, "switch back to Ollama")
    said.clear()
    n = len(w.ol_loads)
    a, eff = settings.apply({"ollama_ctx": 16384})
    await A._brain_changed(a, notice)
    ok(len(w.ol_loads) == n + 1 and w.ol_loads[-1]["options"]["num_ctx"] == 16384 and "ready (ctx 16384)" in said[-1][1],
       f"context change → 9B reloaded with 16384 ({said[-1:]})")
    settings.apply({"ollama_ctx": 8192})
    logging.getLogger("ora.app").removeHandler(cap)
    settings.save = _sv
    for k, v in saved_cfg.items():
        setattr(config, k, v)

asyncio.run(app_part())


async def session_part():
    """A turn while Ollama is down: the pre-rendered line plays at once; the notice names Ollama."""
    import numpy as np
    from ora import memory
    from ora.session import Session
    config.MEMORY_DIR = str(Path(tempfile.mkdtemp()) / "mem")
    config.HIBERNATE_MINUTES = 0
    sent = []

    class WS:
        async def send_text(self, s): sent.append(json.loads(s))
        async def send_bytes(self, b): pass

    class Stt:
        model_name, device, compute = "fake", "cpu", "int8"
        async def transcribe(self, audio): return "hello there"
        async def run(self, fn, *a): return fn(*a)

    class Tts:
        engine, sr, ready = "classic", 24000, None
        def __init__(self): self.said = []
        def cached_line(self, text): return (b"\x00\x00" * 2400, 0.1) if text == config.BRAIN_DOWN_LINE else None
        def say(self, tid, seq, text): self.said.append(text); return True
        def cancel(self, *a, **k): pass
        def alive(self): return True

    class E:
        pass
    w = R1World()
    w.down = True
    brain, ol, _ = make(w, ensure=lambda: {"ok": False, "error": "ORA couldn't find ollama.exe"})
    ol.down = "nothing answers at http://127.0.0.1:11434"
    e = E()
    e.vad = None; e.stt = Stt(); e.llm = brain; e.health = _H(); e.sessions = {}; e.tts = Tts()
    s = Session(WS(), e, "t")
    e.sessions["t"] = s
    t0 = _time.perf_counter()
    try:
        await s.start_turn(text="hello there")
        if s.turn is not None and s.turn.task is not None:
            await asyncio.wait_for(s.turn.task, 10)
    except Exception as exc:
        ok(False, f"turn raised {exc!r}")
    took = _time.perf_counter() - t0
    toks = "".join(m.get("text", "") for m in sent if m.get("type") == "token")
    notes = [m for m in sent if m.get("type") == "notice"]
    ok(config.BRAIN_DOWN_LINE in toks and not e.tts.said, f"brain down → pre-rendered line, nothing re-rendered ({toks!r}, said {e.tts.said})")
    ok(notes and "Ollama isn't running" in notes[-1].get("text", "") and took < 3.0, f"notice names Ollama, turn ended in {took:.2f} s")
    ok(not any(m.get("role") == "user" and m.get("content") == "hello there" for m in s.history), "failed turn leaves no dangling user line")

try:
    asyncio.run(session_part())
except Exception as exc:
    import traceback; traceback.print_exc()
    ok(False, f"session part crashed: {exc!r}")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
