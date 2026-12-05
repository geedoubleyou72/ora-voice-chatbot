"""A4 O3 headless — console events, single instance, graceful stop, quiet worker exit. `python tests/test_shutdown.py`"""
from __future__ import annotations
import asyncio, sys, threading, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "httpx" not in sys.modules:
    try: import httpx  # noqa
    except Exception: sys.modules["httpx"] = types.ModuleType("httpx")

class _Any:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return lambda *a, **k: (lambda f: f)
    def __call__(self, *a, **k): return self
class _Resp:
    def __init__(self, body, status_code=200): self.body, self.status_code = body, status_code
fa = types.ModuleType("fastapi"); fa.FastAPI = _Any; fa.Request = object; fa.WebSocket = object
fa.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
fr = types.ModuleType("fastapi.responses"); fr.FileResponse = object; fr.JSONResponse = _Resp
fs = types.ModuleType("fastapi.staticfiles"); fs.StaticFiles = _Any
for k, v in {"fastapi": fa, "fastapi.responses": fr, "fastapi.staticfiles": fs}.items():
    try: __import__(k)
    except Exception: sys.modules[k] = v

from ora import winconsole as W, tts as T  # noqa: E402
PASS = FAIL = 0
def ok(c, n):
    global PASS, FAIL
    if c: PASS += 1; print(f"  ok   {n}")
    else: FAIL += 1; print(f"  FAIL {n}")

print("console events")
ok(W.server_action(W.CTRL_C) == (False, False, ""), "server: Ctrl+C left to uvicorn (SIGINT)")
ok(W.server_action(W.CTRL_BREAK) == (True, False, "Ctrl+Break"), "server: Ctrl+Break → stop, no wait")
ok(W.server_action(W.CTRL_CLOSE) == (True, True, "console closed"), "server: window X → stop and wait for shutdown")
ok(W.server_action(W.CTRL_SHUTDOWN)[1] and W.server_action(W.CTRL_LOGOFF)[1], "server: log off / shutdown wait too")
ok(W.worker_action(W.CTRL_C) == (True, False) and W.worker_action(W.CTRL_BREAK) == (True, False), "worker: ignores Ctrl+C / Ctrl+Break")
ok(W.worker_action(W.CTRL_CLOSE) == (True, True), "worker: on close blocks (server stops it over the pipe)")
ok(W.install_worker() is False and W.install_server(lambda r: None, threading.Event()) is False, "no-op off Windows")

try:
    from ora import app as APP
except Exception as exc:
    ok(False, f"import ora.app ({type(exc).__name__}: {exc})"); print(f"\n{PASS} passed, {FAIL} failed"); sys.exit(1)

print("single instance")
s1 = APP.claim_port("127.0.0.1", 0)
port = s1.getsockname()[1]
t0 = time.monotonic()
try:
    APP.claim_port("127.0.0.1", port, tries=2, gap_s=0.1); second = True
except OSError:
    second = False
ok(not second, f"second launch can't bind the port (refused after {time.monotonic() - t0:.1f} s)")
ok(not APP._ora_answers("127.0.0.1", port), "bound-but-silent port is not mistaken for a running ORA")
s1.close()
s2 = APP.claim_port("127.0.0.1", port); ok(s2 is not None, "port free again → claimed"); s2.close()

print("graceful stop")
class Srv: should_exit = False
class FakeTts: shutting_down = False
APP._server, APP.engines.tts = Srv(), FakeTts()
APP.request_stop("console closed")
ok(APP._server.should_exit and APP.engines.tts.shutting_down and APP._stop["reason"] == "console closed", "request_stop → uvicorn exits, worker marked as shutting down")
t = APP._stop["t0"]; APP.request_stop("again"); ok(APP._stop["t0"] == t and APP._stop["reason"] == "console closed", "second request ignored (first reason kept)")

class Req:
    def __init__(self, host, hdr): self.client = types.SimpleNamespace(host=host); self.headers = hdr
async def api():
    APP._stop.update(t0=None, reason=""); APP._server.should_exit = False
    r = await APP.api_shutdown(Req("192.168.1.9", {"x-ora-quit": "1"})); ok(r.status_code == 403, "/api/shutdown refuses another machine")
    r = await APP.api_shutdown(Req("127.0.0.1", {})); ok(r.status_code == 403, "/api/shutdown refuses without the header (a web page can't call it)")
    r = await APP.api_shutdown(Req("127.0.0.1", {"x-ora-quit": "1"})); await asyncio.sleep(0.3)
    ok(r.status_code == 200 and APP._server.should_exit and "relaunch" in APP._stop["reason"], "/api/shutdown from run.bat → clean stop")
asyncio.run(api())

print("voice worker exit")
posted = []
class Conn:
    def recv(self): raise EOFError
class Proc:
    exitcode = None
    def join(self, timeout=None): self.exitcode = 3221225477
loop = asyncio.new_event_loop()
px = T.TtsProxy(loop, lambda m: posted.append(m)); px._post = lambda fn, *a: posted.append(a[0])
p = Proc(); px.proc = p; px.shutting_down = True
px._read_loop(Conn(), p); ok(posted == [], "worker exit during shutdown → no crash report, no respawn")
p = Proc(); px.proc = p; px.shutting_down = False
px._read_loop(Conn(), p); ok(posted and posted[0] == ("crash", 3221225477), f"real crash still reported, exit code reaped ({posted[0][1] if posted else None}, was None)")
loop.close()
print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
