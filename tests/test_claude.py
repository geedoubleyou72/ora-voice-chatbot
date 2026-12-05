"""
A7 E1 headless tests — run with `python tests/test_claude.py`.
Key store (Credential Manager marshalling against a fake advapi32, memory
backend, key hygiene), spend ledger (prices, month-to-date, rollover, cap
gate), and the Anthropic streaming client against an in-memory SSE server:
happy path, no key, cap, HTTP errors, retry, mid-stream error, barge-in,
truncated stream, timeouts, key verification, and no key in any log line.
"""
from __future__ import annotations

import asyncio
import ctypes
import io
import json
import logging
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except Exception:                       # headless VM: import-only stub, the tests inject their own HTTP
        sys.modules["httpx"] = types.ModuleType("httpx")

from ora import config, keystore as K, spend as S, claude as C  # noqa: E402

PASS = FAIL = 0
KEY = "sk-ant-api03-TESTKEY_abcdefghijklmnopqrstuvwxyz0123456789"


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


def raises(fn, exc, kind=None):
    try:
        fn()
    except exc as e:
        return kind is None or getattr(e, "kind", None) == kind
    except Exception:
        return False
    return False


# ================================================================ keystore ====
class FakeAdvapi:
    """Behaves like advapi32's Cred* functions, reading/writing the real ctypes structs."""
    def __init__(self):
        self.vault: dict[str, tuple[bytes, dict]] = {}
        self.err = 0
        self.freed = 0
        self.fail_write = False
        self._keep = []

    def CredWriteW(self, pcred, flags):
        if self.fail_write:
            self.err = 5; return 0
        c = pcred._obj
        blob = ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize)
        self.vault[c.TargetName] = (blob, {"Type": c.Type, "Persist": c.Persist, "UserName": c.UserName,
                                           "Comment": c.Comment})
        return 1

    def CredReadW(self, target, typ, flags, pp):
        if target not in self.vault:
            self.err = K.ERROR_NOT_FOUND; return 0
        blob, _ = self.vault[target]
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        cred = K.CREDENTIALW()
        cred.Type, cred.TargetName = typ, target
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
        self._keep += [buf, cred]
        pp._obj.contents = cred
        return 1

    def CredDeleteW(self, target, typ, flags):
        if self.vault.pop(target, None) is None:
            self.err = K.ERROR_NOT_FOUND; return 0
        return 1

    def CredFree(self, p):
        self.freed += 1


def keystore_tests():
    print("keystore")
    ok(K.clean_key(f'  "{KEY}"\n') == KEY, "clean_key strips quotes + whitespace")
    ok(K.clean_key(f"x-api-key: {KEY}") == KEY, "clean_key strips an 'x-api-key:' prefix")
    ok(K.clean_key(f"ANTHROPIC_API_KEY={KEY}") == KEY, "clean_key strips an env-style prefix")
    ok(raises(lambda: K.clean_key("   "), K.SecretError), "empty key rejected")
    ok(raises(lambda: K.clean_key("sk-ant-abc def ghi jkl mno pqr"), K.SecretError), "key with spaces rejected")
    ok(raises(lambda: K.clean_key("sk-ant-short"), K.SecretError), "too-short key rejected")

    fake = FakeAdvapi()
    cm = K.CredManStore(dll=fake, last_error=lambda: fake.err)
    ok(cm.get(K.ANTHROPIC) is None, "credman: missing → None (ERROR_NOT_FOUND)")
    cm.set(K.ANTHROPIC, KEY)
    blob, meta = fake.vault[K.ANTHROPIC]
    ok(blob == KEY.encode(), "credman: blob written as UTF-8 bytes, exact")
    ok(meta["Type"] == K.CRED_TYPE_GENERIC and meta["Persist"] == K.CRED_PERSIST_LOCAL_MACHINE,
       "credman: generic credential, persisted per machine")
    ok(meta["UserName"] == "ORA" and "Anthropic" in meta["Comment"], "credman: user + comment set")
    ok(cm.get(K.ANTHROPIC) == KEY and fake.freed == 1, "credman: read back exact + CredFree called")
    ok(cm.delete(K.ANTHROPIC) and not cm.delete(K.ANTHROPIC), "credman: delete, then delete again → False")
    fake.fail_write = True
    ok(raises(lambda: cm.set(K.ANTHROPIC, KEY), K.SecretError), "credman: write failure → SecretError")
    fake.err = 5
    ok(raises(lambda: cm.get("other"), K.SecretError) is False, "credman: (sanity) missing other target is not-found")

    fa = FakeAdvapi()
    K.use_store(K.CredManStore(dll=fa, last_error=lambda: fa.err))
    st = K.status()
    ok(st == {"saved": False, "backend": "credman", "error": ""}, f"status() before save → {st}")
    r = K.set_api_key(f" {KEY} ")
    ok(r["saved"] and not r["warning"], "set_api_key saves a clean sk-ant- key, no warning")
    ok(K.get_api_key() == KEY, "get_api_key returns it")
    ok(KEY not in json.dumps(K.status()), "status() never contains the key")
    r = K.set_api_key("abcdefghijklmnopqrstuvwxyz123456")
    ok(r["saved"] and "sk-ant-" in r["warning"], "non sk-ant- key saved with a warning")
    ok(K.clear_api_key() and K.get_api_key() is None, "clear_api_key removes it")
    K.use_store(K.MemoryStore())
    ok(K.status()["backend"] == "memory", "memory backend off Windows")
    red = K.redact(f'{{"error":"bad key {KEY}"}}')
    ok(KEY not in red and "[redacted]" in red, "redact() scrubs key-shaped text")


# ================================================================== spend =====
def spend_tests(tmp: Path):
    print("spend ledger")
    M = "claude-opus-5-5"
    ok(abs(S.cost(M, S.Usage(input_tokens=1_000_000)) - 4.0) < 1e-9, "1M input tokens = $4.00")
    ok(abs(S.cost(M, S.Usage(output_tokens=1_000_000)) - 20.0) < 1e-9, "1M output tokens = $20.00")
    ok(abs(S.cost(M, S.Usage(cache_creation_input_tokens=1_000_000)) - 5.0) < 1e-9, "cache write = 1.25× input")
    ok(abs(S.cost(M, S.Usage(cache_read_input_tokens=1_000_000)) - 0.4) < 1e-9, "cache read = 0.1× input")
    spoken = S.cost(M, S.Usage(input_tokens=600, output_tokens=480))
    ok(0.005 < spoken < 0.02, f"spoken-length hand-off ≈ ${spoken:.4f} (plan says ≈ $0.012)")
    i, o, known = S.price_of("claude-mystery-9")
    ok(not known and (i, o) == (4.0, 20.0), "unknown model → dearest row, flagged")
    ok(S.price_of("claude-opus-5-5-20261001")[2], "dated model id matched by prefix")

    now = [time.mktime((2026, 10, 30, 12, 0, 0, 0, 0, -1))]
    cap = [15.0]
    p = tmp / "spend.jsonl"
    L = S.Ledger(p, cap=lambda: cap[0], clock=lambda: now[0])
    ok(L.month_to_date() == 0.0 and L.check(0.01).ok, "empty ledger: $0, call allowed")
    usd = L.record(model=M, usage=S.Usage(input_tokens=500_000, output_tokens=100_000), purpose="escalate", ms=900, ok=True)
    ok(abs(usd - 4.0) < 1e-9 and abs(L.month_to_date() - 4.0) < 1e-9, "record → $4.00, month-to-date $4.00")
    row = json.loads(p.read_text().splitlines()[0])
    ok(row["month"] == "2026-10" and row["purpose"] == "escalate" and row["in"] == 500_000 and row["ok"],
       "ledger row: month, purpose, tokens, ok")
    ok(all(k not in json.dumps(row) for k in ("sk-ant", "content", "text")), "ledger row carries no content or key")
    with p.open("a") as f:
        f.write("{broken json\n")
    L2 = S.Ledger(p, cap=lambda: cap[0], clock=lambda: now[0])
    ok(abs(L2.month_to_date() - 4.0) < 1e-9, "fresh Ledger re-reads the file; a corrupt line is skipped")
    L2.record(model=M, usage=S.Usage(output_tokens=500_000), purpose="agent", ms=1, ok=True)    # +$10
    ok(abs(L2.month_to_date() - 14.0) < 1e-9, "A6-style row counts against the same cap ($14)")
    v = L2.check(1.5)
    ok(not v.ok and "only $1.000 is left" in v.reason, f"worst case over the cap → refused ({v.reason})")
    ok(L2.check(0.9).ok, "worst case under the cap → allowed")
    L2.record(model=M, usage=S.Usage(output_tokens=60_000), purpose="escalate", ms=1, ok=True)   # +$1.20 → 15.20
    v = L2.check(0.0)
    ok(not v.ok and "cap reached" in v.reason and v.remaining == 0.0, "at/over cap → hard stop")
    now[0] = time.mktime((2026, 11, 1, 0, 5, 0, 0, 0, -1))
    ok(L2.month_to_date() == 0.0 and L2.check(0.01).ok, "new month (local time) → $0, allowed again")
    s = L2.summary()
    ok(s["month"] == "2026-11" and s["cap"] == 15.0 and s["calls"] == 0, f"summary() → {s}")
    cap[0] = 0
    ok(not L2.check(0.0).ok, "cap 0 → every call refused")


# ================================================================= client =====
def sse(events):
    out = []
    for e in events:
        out += [f"event: {e['type']}", "data: " + json.dumps(e), ""]
    return out


def reply(text_parts, *, inp=210, out=96, model="claude-opus-5-5", stop=True):
    ev = [{"type": "message_start", "message": {"id": "msg_1", "model": model, "usage": {"input_tokens": inp, "output_tokens": 1}}},
          {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
          {"type": "ping"}]
    ev += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}} for t in text_parts]
    ev += [{"type": "content_block_stop", "index": 0},
           {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": out}}]
    if stop:
        ev.append({"type": "message_stop"})
    return sse(ev)


class ReadTimeout(Exception):        # same class names httpx uses — the client matches on names
    pass


class ConnectError(Exception):
    pass


class FakeResp:
    def __init__(self, status=200, lines=(), body=b"", fail_after=None, exc=None, delay=0.0):
        self.status_code, self.lines, self.body = status, list(lines), body
        self.fail_after, self.exc, self.delay = fail_after, exc, delay
        self.text = body.decode() if isinstance(body, bytes) else body

    async def aread(self):
        return self.body

    async def aiter_lines(self):
        for i, l in enumerate(self.lines):
            if self.fail_after is not None and i == self.fail_after:
                raise self.exc
            await asyncio.sleep(self.delay)
            yield l

    def json(self):
        return json.loads(self.body)


class FakeHTTP:
    def __init__(self, *script):
        self.script = list(script)
        self.calls, self.opened, self.closed, self.gets = [], 0, 0, []

    def stream(self, method, url, headers=None, json=None):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), "json": json})
        item = self.script.pop(0)
        fake = self

        class CM:
            async def __aenter__(self_):
                if isinstance(item, BaseException):
                    raise item
                fake.opened += 1
                return item

            async def __aexit__(self_, *a):
                if not isinstance(item, BaseException):
                    fake.closed += 1
                return False
        return CM()

    async def get(self, url, headers=None, params=None):
        self.gets.append({"url": url, "headers": dict(headers or {})})
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def mk(tmp: Path, http, *, key=KEY, cap=15.0, name="l.jsonl"):
    L = S.Ledger(tmp / name, cap=lambda: cap)
    return C.ClaudeClient(http=http, ledger=L, key=lambda: key, retry_delay=0.0), L


def rows(L):
    return [json.loads(x) for x in L.path.read_text().splitlines()] if L.path.exists() else []


async def client_tests(tmp: Path):
    print("Claude streaming client (fake SSE server)")
    msgs, nm_sys = C.normalize_messages([
        {"role": "assistant", "content": "Hi, I'm ORA."},
        {"role": "system", "content": "extra rule"},
        {"role": "user", "content": "first"}, {"role": "user", "content": "second"},
        {"role": "assistant", "content": ""}, {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "the question"}, {"role": "assistant", "content": "dangling"}])
    ok([m["role"] for m in msgs] == ["user", "assistant", "user"] and msgs[0]["content"] == "first\n\nsecond"
       and nm_sys == "extra rule", "normalize: leading assistant dropped, runs merged, system lifted, ends on user")

    # happy path
    http = FakeHTTP(FakeResp(lines=reply(["The short ", "answer is ", "forty two."])))
    cl, L = mk(tmp, http, name="happy.jsonl")
    call = cl.call([{"role": "user", "content": "What is the answer?"}], system="Speak briefly.")
    got = [p async for p in call]
    r = call.result
    ok(got == ["The short ", "answer is ", "forty two."], "text deltas yielded in order")
    ok(r.ok and r.text == "The short answer is forty two." and r.stop_reason == "end_turn", "result: ok, full text, stop_reason")
    ok(r.usage.input_tokens == 210 and r.usage.output_tokens == 96 and not r.usage.estimated, "usage from message_start + message_delta")
    ok(abs(r.usd - S.cost("claude-opus-5-5", S.Usage(input_tokens=210, output_tokens=96))) < 1e-9, f"cost ${r.usd:.5f} matches price table")
    ok(r.ttft_ms is not None and r.ms >= r.ttft_ms, f"ttft {r.ttft_ms} ms ≤ total {r.ms} ms")
    req = http.calls[0]
    ok(req["url"].endswith("/v1/messages") and req["method"] == "POST", "POST /v1/messages")
    ok(req["headers"]["x-api-key"] == KEY and req["headers"]["anthropic-version"] == "2023-06-01", "x-api-key + anthropic-version headers")
    b = req["json"]
    ok(b["model"] == "claude-opus-5-5" and b["stream"] is True and b["system"] == "Speak briefly."
       and b["max_tokens"] == config.A7_MAX_TOKENS and "temperature" not in b, "body: model, stream, system, max_tokens")
    ok(b["max_tokens"] >= 2048 and b["output_config"] == {"effort": "low"}, f"room for thinking: max_tokens {b['max_tokens']}, effort low")
    ok(http.closed == 1, "HTTP stream closed")
    rr = rows(L)
    ok(len(rr) == 1 and rr[0]["ok"] and rr[0]["purpose"] == "escalate", "one ledger row written")

    # no key → nothing leaves the PC
    http = FakeHTTP()
    cl, L = mk(tmp, http, key=None, name="nokey.jsonl")
    try:
        [p async for p in cl.call([{"role": "user", "content": "hi"}])]
        ok(False, "no key raises")
    except C.ClaudeError as e:
        ok(e.kind == "no_key" and "key" in e.spoken.lower(), f"no key → ClaudeError no_key, spoken: {e.spoken!r}")
    ok(not http.calls and not rows(L), "no key → no request, no ledger row")

    # cap → nothing leaves the PC
    http = FakeHTTP()
    cl, L = mk(tmp, http, cap=15.0, name="cap.jsonl")
    L.record(model="claude-opus-5-5", usage=S.Usage(output_tokens=750_000), purpose="agent", ms=1, ok=True)   # $15
    try:
        await cl.ask([{"role": "user", "content": "hi"}])
        ok(False, "cap raises")
    except C.ClaudeError as e:
        ok(e.kind == "cap" and "budget" in e.spoken, f"cap reached → ClaudeError cap ({e.detail})")
    ok(not http.calls and len(rows(L)) == 1, "cap → no request, no new ledger row")

    # 401 with the key echoed back in the body
    body = json.dumps({"type": "error", "error": {"type": "authentication_error", "message": f"invalid x-api-key {KEY}"}}).encode()
    http = FakeHTTP(FakeResp(status=401, body=body))
    cl, L = mk(tmp, http, name="401.jsonl")
    buf = io.StringIO()
    h = logging.StreamHandler(buf); h.setLevel(logging.DEBUG)
    lg = logging.getLogger("ora"); lg.addHandler(h); lg.setLevel(logging.DEBUG)
    try:
        await cl.ask([{"role": "user", "content": "hi"}])
        ok(False, "401 raises")
    except C.ClaudeError as e:
        ok(e.kind == "auth" and e.status == 401 and KEY not in str(e), "401 → auth, key redacted from the error")
    ok(len(http.calls) == 1, "401 is not retried")
    rr = rows(L)
    ok(len(rr) == 1 and not rr[0]["ok"] and rr[0]["usd"] == 0 and rr[0]["note"] == "auth", "failed call logged in ledger at $0")

    # 404 model
    http = FakeHTTP(FakeResp(status=404, body=b'{"type":"error","error":{"type":"not_found_error","message":"model: claude-x"}}'))
    cl, _ = mk(tmp, http, name="404.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "hi"}], model="claude-x")
    except C.ClaudeError as e:
        ok(e.kind == "not_found" and "model" in e.spoken, "404 → not_found (wrong model id is spoken plainly)")

    # 529 then success → one retry
    http = FakeHTTP(FakeResp(status=529, body=b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'),
                    FakeResp(lines=reply(["Back again."])))
    cl, L = mk(tmp, http, name="retry.jsonl")
    r = await cl.ask([{"role": "user", "content": "hi"}])
    ok(r.ok and r.text == "Back again." and len(http.calls) == 2, "529 → retried once → answered")
    ok(len(rows(L)) == 1, "retry still = one ledger row for the call")

    # 529 twice → overloaded
    http = FakeHTTP(*[FakeResp(status=529, body=b'{"type":"error","error":{"type":"overloaded_error","message":"x"}}') for _ in range(2)])
    cl, _ = mk(tmp, http, name="retry2.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "hi"}]); ok(False, "529×2 raises")
    except C.ClaudeError as e:
        ok(e.kind == "overloaded" and len(http.calls) == 2, "529 twice → overloaded after exactly 2 tries")

    # error event mid-stream after text → no retry, partial usage estimated
    lines = reply(["Part one. ", "Part two. "], stop=False)[:-6]  # cut before message_delta
    lines += sse([{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}])
    http = FakeHTTP(FakeResp(lines=lines))
    cl, L = mk(tmp, http, name="midstream.jsonl")
    call = cl.call([{"role": "user", "content": "hi"}])
    got = []
    try:
        async for p in call:
            got.append(p)
        ok(False, "mid-stream error raises")
    except C.ClaudeError as e:
        ok(e.kind == "overloaded" and got == ["Part one. ", "Part two. "] and len(http.calls) == 1,
           "mid-stream error after text → raised, not retried (no repeated speech)")
    r = call.result
    ok(r.usage.estimated and r.usage.output_tokens > 1 and r.usd > 0, f"partial answer billed by estimate (${r.usd:.5f})")

    # barge-in: consumer stops after 2 pieces
    http = FakeHTTP(FakeResp(lines=reply([f"clause {i}. " for i in range(10)]), delay=0.001))
    cl, L = mk(tmp, http, name="barge.jsonl")
    call = cl.call([{"role": "user", "content": "long one"}])
    n = 0
    async for _ in call:
        n += 1
        if n == 2:
            break
    await call.aclose()
    r = call.result
    ok(r.cancelled and not r.ok and r.text == "clause 0. clause 1. ", "barge-in: aclose() → cancelled, text so far kept")
    ok(http.closed == 1, "barge-in closes the HTTP stream immediately")
    rr = rows(L)
    ok(len(rr) == 1 and rr[0]["note"] == "cancelled" and rr[0].get("est"), "barge-in: ledger row (cancelled, estimated output)")

    # task cancellation (session cancels the turn task)
    http = FakeHTTP(FakeResp(lines=reply(["a. "] * 50), delay=0.01))
    cl, L = mk(tmp, http, name="cancel.jsonl")

    async def consume():
        async for _ in cl.call([{"role": "user", "content": "x"}]):
            pass
    t = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0)
    ok(len(rows(L)) == 1 and rows(L)[0]["note"] == "cancelled" and http.closed == 1, "task.cancel() → stream closed + ledger row")

    # stream ends without message_stop
    http = FakeHTTP(FakeResp(lines=reply(["Half"], stop=False)), FakeResp(lines=reply(["unused"])))
    cl, _ = mk(tmp, http, name="trunc.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "hi"}]); ok(False, "truncated raises")
    except C.ClaudeError as e:
        ok(e.kind == "stream" and len(http.calls) == 1, "no message_stop → 'stream' error, not retried after text")

    # read timeout before any text → retried once, then timeout
    http = FakeHTTP(FakeResp(lines=reply(["x"]), fail_after=0, exc=ReadTimeout("read")),
                    FakeResp(lines=reply(["x"]), fail_after=0, exc=ReadTimeout("read")))
    cl, _ = mk(tmp, http, name="timeout.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "hi"}]); ok(False, "timeout raises")
    except C.ClaudeError as e:
        ok(e.kind == "timeout" and len(http.calls) == 1, f"ReadTimeout → timeout, not retried ({len(http.calls)} call)")

    # connect error → retried once → success
    http = FakeHTTP(ConnectError("dns"), FakeResp(lines=reply(["Online."])))
    cl, _ = mk(tmp, http, name="conn.jsonl")
    r = await cl.ask([{"role": "user", "content": "hi"}])
    ok(r.ok and r.text == "Online." and len(http.calls) == 2, "ConnectError → retried once → answered")
    http = FakeHTTP(ConnectError("dns"), ConnectError("dns"))
    cl, L = mk(tmp, http, name="conn2.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "hi"}]); ok(False, "offline raises")
    except C.ClaudeError as e:
        ok(e.kind == "network" and "reach" in e.spoken, f"offline → network, spoken: {e.spoken!r}")

    # empty question
    try:
        await mk(tmp, FakeHTTP(), name="empty.jsonl")[0].ask([{"role": "user", "content": "  "}]); ok(False, "empty raises")
    except C.ClaudeError as e:
        ok(e.kind == "bad_request", "empty question → bad_request, no request")

    # verify_key
    http = FakeHTTP(FakeResp(body=json.dumps({"data": [{"id": "claude-opus-5-5"}, {"id": "claude-x"}]}).encode()))
    cl, _ = mk(tmp, http, name="v.jsonl")
    v = await cl.verify_key()
    ok(v["ok"] and v["model_listed"] and http.gets[0]["url"].endswith("/v1/models"), "verify_key: 200 → ok, model listed")
    http = FakeHTTP(FakeResp(status=401, body=b'{"error":{"type":"authentication_error","message":"invalid x-api-key"}}'))
    v = await mk(tmp, http, name="v2.jsonl")[0].verify_key()
    ok(not v["ok"] and v["kind"] == "auth", "verify_key: 401 → auth, no exception")
    v = await mk(tmp, FakeHTTP(ConnectError("x")), name="v3.jsonl")[0].verify_key()
    ok(not v["ok"] and v["kind"] == "network", "verify_key: offline → network, no exception")
    v = await mk(tmp, FakeHTTP(), key=None, name="v4.jsonl")[0].verify_key()
    ok(not v["ok"] and v["kind"] == "no_key", "verify_key: no key → no_key")

    logs = buf.getvalue()
    lg.removeHandler(h)
    ok(KEY not in logs and "sk-ant-api03" not in logs, "no log line contains the key")
    ok("claude escalate claude-opus-5-5: ok" in logs and "$" in logs and "ttft" in logs, "one summary log line per call (state, ttft, $)")
    ok("What is the answer" not in logs and "forty two" not in logs, "log lines carry lengths, never the conversation")
    line = next(l for l in logs.splitlines() if ": ok —" in l)
    print("    sample:", line)


def search_reply(pre="I'll look that up.", answer=("Lando Norris won the Singapore Grand Prix on Sunday, ",
                "with Max Verstappen second and Charles Leclerc third."), searches=1, inp=9200, out=60, query="F1 Singapore Grand Prix 2026 winner",
                 stop="end_turn"):
    ev = [{"type": "message_start", "message": {"id": "m", "model": "claude-opus-5-5", "usage": {"input_tokens": 320, "output_tokens": 1}}}]
    i = 0
    if pre:
        ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
               {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": pre}},
               {"type": "content_block_stop", "index": i}]
        i += 1
    for _ in range(searches):
        ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "server_tool_use", "id": f"srvtoolu_{i}", "name": "web_search", "input": {}}},
               {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": '{"query": "'}},
               {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": query + '"}'}},
               {"type": "content_block_stop", "index": i},
               {"type": "content_block_start", "index": i + 1, "content_block": {"type": "web_search_tool_result", "tool_use_id": f"srvtoolu_{i}",
                                                                                  "content": [{"type": "web_search_result", "title": "Race report", "url": "https://example.com/r",
                                                                                               "encrypted_content": "ENC123==", "page_age": "October 5, 2026"}]}},
               {"type": "content_block_stop", "index": i + 1}]
        i += 2
    if answer:
        ev += [{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": "", "citations": []}}]
        for t in answer:
            ev.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": t}})
        ev += [{"type": "content_block_delta", "index": i, "delta": {"type": "citations_delta", "citation": {"type": "web_search_result_location", "url": "https://example.com/r", "cited_text": "Norris won", "encrypted_index": "IDX9"}}},
               {"type": "content_block_stop", "index": i}]
    ev += [{"type": "message_delta", "delta": {"stop_reason": stop},
            "usage": {"input_tokens": inp, "output_tokens": out, "server_tool_use": {"web_search_requests": searches}}},
           {"type": "message_stop"}]
    return sse(ev)


async def search_tests(tmp: Path):
    print("A7.1 web search on the stream")
    from ora import escalate as X
    tools = [X.search_tool()]
    t = tools[0]
    ok(t["type"] == "web_search_20250305" and t["name"] == "web_search" and t["max_uses"] == 2, f"tool: {t['type']}, max_uses {t['max_uses']}")
    ok(t["user_location"] == {"type": "approximate", "city": "Exampletown", "region": "Texas", "country": "US", "timezone": "America/Chicago"},
       "user_location = Exampletown, TX, America/Chicago")
    M = "claude-opus-5-5"
    ok(S.worst_case(M, 1000, 400, 2) - S.worst_case(M, 1000, 400, 0) >= 0.02 + 2 * 8000 * 4 / 1e6 - 1e-9,
       "worst case adds $0.01 + ~8k result tokens per allowed search")
    ok(abs(S.cost(M, S.Usage(web_search_requests=3)) - 0.03) < 1e-9, "each search costs $0.01")

    http = FakeHTTP(FakeResp(lines=search_reply()))
    cl, L = mk(tmp, http, name="search.jsonl")
    call = cl.call([{"role": "user", "content": "who won the last F1 race"}], tools=tools)
    got = [p async for p in call]
    r = call.result
    kinds = ["S" if isinstance(p, C.Search) else "t" for p in got]
    ok(kinds[0] == "S" and set(kinds[1:]) == {"t"}, f"Search event first, then text ({''.join(kinds)})")
    ok(r.text == "Lando Norris won the Singapore Grand Prix on Sunday, with Max Verstappen second and Charles Leclerc third.",
       "only the answer is text — citations ignored")
    ok(r.dropped == "I'll look that up." and "look that up" not in r.text, "pre-search sentence held and dropped, never spoken")
    ok(r.queries == ["F1 Singapore Grand Prix 2026 winner"], f"query captured for the log: {r.queries}")
    ok(r.usage.web_search_requests == 1 and r.usage.input_tokens == 9200, "usage: 1 search, result tokens counted from message_delta")
    want = S.cost(M, S.Usage(input_tokens=9200, output_tokens=60, web_search_requests=1))
    ok(abs(r.usd - want) < 1e-9 and 0.03 < r.usd < 0.08, f"searched answer ${r.usd:.4f} (done-criteria ≤ $0.08)")
    row = rows(L)[-1]
    ok(row["search"] == 1 and abs(row["usd"] - want) < 1e-9, "ledger row carries search count + cost")
    b = http.calls[0]["json"]
    ok(b["tools"] == tools, "tools sent in the request")

    # no search, short answer: held until the end, then spoken
    http = FakeHTTP(FakeResp(lines=reply(["Yes, ", "it is."])))
    cl, _ = mk(tmp, http, name="s2.jsonl")
    call = cl.call([{"role": "user", "content": "is water wet"}], tools=tools)
    got = [p async for p in call]
    ok(got == ["Yes, ", "it is."] and call.result.usage.web_search_requests == 0, "short unsearched answer still spoken (flushed at the end)")
    # long answer without search: streams once past the hold
    parts = ["Torque is rotational force: ", "the force times the distance from the pivot, ", "measured in newton metres or pound feet."]
    http = FakeHTTP(FakeResp(lines=reply(parts)))
    cl, _ = mk(tmp, http, name="s3.jsonl")
    call = cl.call([{"role": "user", "content": "what is torque"}], tools=tools)
    got = [p async for p in call]
    ok("".join(got) == "".join(parts) and got == parts, "long unsearched answer: held pieces released at 60 chars, nothing lost or reordered")
    # two searches, no preamble
    http = FakeHTTP(FakeResp(lines=search_reply(pre="", searches=2)))
    cl, _ = mk(tmp, http, name="s4.jsonl")
    r = await cl.ask([{"role": "user", "content": "x"}], tools=tools)
    ok(r.usage.web_search_requests == 2 and len(r.queries) == 2 and r.ok, "two searches counted")
    # console has web search disabled → retried once without tools
    body = json.dumps({"error": {"type": "invalid_request_error", "message": "Web search is not enabled for this organization."}}).encode()
    http = FakeHTTP(FakeResp(status=400, body=body), FakeResp(lines=reply(["I can't look that up right now, but here's what I know."])))
    cl, _ = mk(tmp, http, name="s5.jsonl")
    r = await cl.ask([{"role": "user", "content": "x"}], tools=tools)
    ok(r.ok and r.search_off and "tools" not in http.calls[1]["json"], "web search disabled (400) → asked again without it")
    # 15:30 failure: a long search turn paused (stop_reason pause_turn) with no answer yet → resume it
    paused = search_reply(answer=(), stop="pause_turn", inp=14567, out=480)
    resumed = reply(["Russia is dealing with a measles outbreak in several regions, ", "health officials say cases are rising."], inp=15000, out=40)
    http = FakeHTTP(FakeResp(lines=paused), FakeResp(lines=resumed))
    cl, L = mk(tmp, http, name="pause.jsonl")
    call = cl.call([{"role": "user", "content": "what's the situation with the Russian plague"}], tools=tools)
    got = [p async for p in call]
    r = call.result
    ok(r.ok and r.continues == 1 and len(http.calls) == 2 and r.text.startswith("Russia is dealing"), f"pause_turn resumed once → answer ({len(r.text)} chars)")
    echo = http.calls[1]["json"]["messages"][-1]
    types_ = [b["type"] for b in echo["content"]]
    ok(echo["role"] == "assistant" and types_ == ["text", "server_tool_use", "web_search_tool_result"], f"paused turn echoed back: {types_}")
    stu = echo["content"][1]
    ok(stu["input"] == {"query": "F1 Singapore Grand Prix 2026 winner"} and stu["id"] == "srvtoolu_1" and "_json" not in stu,
       "server_tool_use echoed with id + parsed input")
    ok(echo["content"][2]["content"][0]["encrypted_content"] == "ENC123==", "search result echoed with encrypted_content intact")
    ok(echo["content"][0]["text"] == "I'll look that up.", "paused text echoed unchanged (not spoken)")
    ok(http.calls[1]["json"]["tools"] == tools and http.calls[1]["json"]["messages"][0]["role"] == "user", "resume keeps tools + original question")
    ok(r.usage.input_tokens == 14567 + 15000 and r.usage.output_tokens == 480 + 40 and r.usage.web_search_requests == 1,
       f"usage summed across both requests (in {r.usage.input_tokens}, out {r.usage.output_tokens})")
    ok(len(rows(L)) == 1 and rows(L)[-1]["in"] == 29567, "one ledger row for the whole call")
    # 16:06: answer arrived all at once at the end (ttft = total) → after a search, text streams straight out
    blocks = ["Officials report a small cluster ", "of plague cases in the Altai region, ", "all treated with antibiotics. ",
              "No spread to cities has been seen, ", "and travel is not restricted."]
    lines = search_reply(pre="", answer=())[:-6]          # up to (not incl.) message_delta/stop
    ev = []
    for k, txt in enumerate(blocks):
        idx = 10 + k
        ev += [{"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": "", "citations": []}},
               {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": txt}},
               {"type": "content_block_stop", "index": idx}]
    ev += [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"input_tokens": 9000, "output_tokens": 80,
            "server_tool_use": {"web_search_requests": 1}}}, {"type": "message_stop"}]
    http = FakeHTTP(FakeResp(lines=lines + sse(ev), delay=0.004))
    cl, _ = mk(tmp, http, name="stream.jsonl")
    call = cl.call([{"role": "user", "content": "plague news"}], tools=tools)
    got = [p async for p in call if isinstance(p, str)]
    r = call.result
    ok(got == blocks, "five short cited blocks after the search: each released as it arrives (none held)")
    ok(r.ttft_ms is not None and r.ms - r.ttft_ms >= 30, f"first words {r.ms - r.ttft_ms} ms before the end of the stream (was 0 at 16:06)")
    ok(all(k in r.marks for k in ("search", "results", "text")) and r.marks["search"] <= r.marks["results"] <= r.marks["text"],
       f"timeline marks: {r.marks}")

    # 16:01 failure shape: thinking blocks + search, then the answer — thinking never spoken
    th = [{"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
          {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "The user wants current plague news in Russia. I should search."}},
          {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG=="}},
          {"type": "content_block_stop", "index": 0}]
    lines = search_reply(pre="")
    lines = lines[:3] + sse(th) + lines[3:]
    http = FakeHTTP(FakeResp(lines=lines))
    cl, _ = mk(tmp, http, name="think.jsonl")
    r = await cl.ask([{"role": "user", "content": "plague in Russia"}], tools=tools)
    ok(r.ok and r.text.startswith("Lando Norris") and "should search" not in r.text, "thinking blocks skipped, answer spoken")
    # model rejects effort → asked again without it
    http = FakeHTTP(FakeResp(status=400, body=b'{"error":{"type":"invalid_request_error","message":"output_config.effort is not supported for this model"}}'),
                    FakeResp(lines=reply(["Fine without effort."])))
    cl, _ = mk(tmp, http, name="eff.jsonl")
    r = await cl.ask([{"role": "user", "content": "x"}])
    ok(r.ok and "output_config" not in http.calls[1]["json"], "effort rejected (400) → retried without output_config")

    # a search turn that ends with no text at all → 'empty' error, never silence
    http = FakeHTTP(FakeResp(lines=search_reply(answer=(), stop="end_turn")))
    cl, L = mk(tmp, http, name="empty2.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "x"}], tools=tools); ok(False, "empty raises")
    except C.ClaudeError as e:
        ok(e.kind == "empty" and "answer back" in e.spoken and "stop_reason end_turn" in e.detail, f"no text back → 'empty': {e.detail[:90]}")
    ok(rows(L)[-1]["usd"] > 0.01 and rows(L)[-1]["note"] == "empty", "still billed + noted in the ledger")
    # pause_turn that never finishes → bounded
    http = FakeHTTP(*[FakeResp(lines=search_reply(pre="", answer=(), stop="pause_turn")) for _ in range(4)])
    cl, _ = mk(tmp, http, name="pause4.jsonl")
    try:
        await cl.ask([{"role": "user", "content": "x"}], tools=tools); ok(False, "endless pause raises")
    except C.ClaudeError as e:
        ok(e.kind == "empty" and len(http.calls) == 1 + C.MAX_CONTINUES, f"endless pause_turn stops after {C.MAX_CONTINUES} resumes")

    # barge-in during the search: searches billed by estimate
    lines = search_reply()[:-12]            # cut after the search result, before the answer finishes
    http = FakeHTTP(FakeResp(lines=lines, delay=0.001))
    cl, L = mk(tmp, http, name="s6.jsonl")
    call = cl.call([{"role": "user", "content": "x"}], tools=tools)
    async for p in call:
        if isinstance(p, C.Search):
            break
    await call.aclose()
    r = call.result
    ok(r.cancelled and r.usage.web_search_requests == 1 and r.usage.estimated and rows(L)[-1]["usd"] >= 0.01,
       "barge-in mid-search → search still billed (estimated)")


def main():
    keystore_tests()
    with tempfile.TemporaryDirectory() as d:
        spend_tests(Path(d))
        asyncio.run(client_tests(Path(d)))
        asyncio.run(search_tests(Path(d)))
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
