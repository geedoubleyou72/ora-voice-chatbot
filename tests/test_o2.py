"""
A4 O2 headless tests — run with `python tests/test_o2.py`.
LM Studio idle TTL on every request, the keep-warm ping, health probes skipped
mid-turn, and the per-turn metrics fields added for the latency analysis.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import test_claude as TC                    # noqa: E402  (httpx stub + fake HTTP)
from ora import config, llm as L, health as H   # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class Resp:
    def __init__(self, body): self.status_code, self._b, self.text = 200, body, json.dumps(body)
    def json(self): return self._b


class Http(TC.FakeHTTP):
    def __init__(self, *script):
        super().__init__(*script); self.posts = []
    async def post(self, url, json=None, timeout=None):
        self.posts.append({"url": url, "json": json})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


async def llm_tests():
    print("LM Studio idle TTL + keep-warm")
    chunk = lambda d, f=None: "data: " + json.dumps({"choices": [{"delta": d, "finish_reason": f}]})
    http = Http(TC.FakeResp(lines=[chunk({"content": "Hi."}, "stop")]),
                Resp({"choices": [{"message": {"content": "k"}}]}), ConnectionError("down"))
    lm = L.LmStudio(); lm._client = http; lm.model = lambda: "llama-3.1-8b"
    lm.last_used = 0
    [e async for e in lm.stream_events([{"role": "user", "content": "x"}])]
    ok(http.calls[0]["json"]["ttl"] == config.LLM_TTL_S == 86400, "chat request carries ttl 86400 (no 60-min JIT unload)")
    ok(lm.last_used > 0, "idle clock reset by a turn")
    ms = await lm.keep_warm("You are ORA.")
    b = http.posts[0]["json"]
    ok(ms is not None and b["max_tokens"] == 1 and b["ttl"] == 86400 and b["messages"][0]["content"] == "You are ORA.",
       f"keep-warm = 1-token request with the system prompt + ttl ({ms:.1f} ms)")
    ok(lm.warm_pings == 1, "ping counted")
    ok(await lm.keep_warm() is None, "keep-warm never raises when LM Studio is down")


async def health_tests():
    print("health loop skips probes mid-turn")
    class Fake(H.Health):
        def __init__(self): self.listeners, self.refreshes = set(), 0
        async def refresh(self, **kw):
            self.refreshes += 1; return {}
    class S:
        def __init__(self, busy): self.turn = object() if busy else None
        async def send_json(self, o): pass
    h = Fake(); s = S(True); h.listeners.add(s)
    config.HEALTH_INTERVAL_S = 0.01
    t = asyncio.create_task(h._loop()); await asyncio.sleep(0.08)
    ok(h.refreshes == 0, "no GPU/LM Studio probe while a turn is running")
    s.turn = None; await asyncio.sleep(0.08); t.cancel()
    ok(h.refreshes > 0, f"probes resume between turns ({h.refreshes})")


async def appearance_tests():
    print("A5 stage appearance: saved via WS, echoed to other tabs, in hello")
    import tempfile
    stub = types.ModuleType("fastapi")
    class _Any:
        def __init__(self, *a, **k): pass
        def __getattr__(self, n): return lambda *a, **k: (lambda f: f)
        def __call__(self, *a, **k): return self
    stub.FastAPI = _Any; stub.Request = object; stub.WebSocket = object
    stub.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
    resp = types.ModuleType("fastapi.responses"); resp.FileResponse = object; resp.JSONResponse = object
    stat = types.ModuleType("fastapi.staticfiles"); stat.StaticFiles = _Any
    sys.modules.setdefault("fastapi", stub); sys.modules.setdefault("fastapi.responses", resp); sys.modules.setdefault("fastapi.staticfiles", stat)
    from ora import app as APP, settings as ST
    ST.PATH = Path(tempfile.mkdtemp()) / "settings.json"
    sent = {"a": [], "b": []}
    class S:
        def __init__(self, k): self.k = k
        async def send_json(self, o): sent[self.k].append(o)
        async def notice(self, *a, **k): pass
    a, b = S("a"), S("b")
    APP.engines.sessions = {"a": a, "b": b}
    blob = {"v": 1, "on": True, "form": "singularity", "forms": {"singularity": {"mode": "pulsar"}}, "ui": {"glassOp": 30}}
    await APP.handle_control(a, {"type": "appearance", "data": blob})
    saved = json.loads(ST.PATH.read_text())
    ok(saved.get("_appearance", {}).get("form") == "singularity", "saved to settings.json under _appearance")
    ok(not sent["a"] and sent["b"] and sent["b"][0]["data"]["forms"]["singularity"]["mode"] == "pulsar", "other open tab told; sender not echoed")
    ST._appearance.clear(); ST.load()
    ok(ST.appearance().get("form") == "singularity", "survives a restart (reloaded from disk)")


def config_tests():
    print("config")
    ok(config.LLM_KEEPWARM_MIN == 20 and config.FIRST_CHUNK_MAX_CHARS == 40, "keep-warm 20 min; first-clause soft max unchanged")


def main():
    asyncio.run(llm_tests())
    asyncio.run(health_tests())
    asyncio.run(appearance_tests())
    config_tests()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
