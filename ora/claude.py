"""
A7 Anthropic streaming client — Messages API over the httpx ORA already has.

    call = ClaudeClient().call(messages, system=SPOKEN_PROMPT)
    async for piece in call:          # text deltas, straight into the ClauseChunker
        ...
    call.result                       # text, usage, $ cost, ttft, total ms

Gates before any network: key present (keystore) and the month's budget
(spend.Ledger.check with the worst-case price). Every call that reaches the
network is written to the spend ledger — including ones cut short by a
barge-in (output tokens then estimated from the text received) and failures.
Errors raise ClaudeError with a `kind` the session maps to one spoken line;
the key never appears in logs or error text.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import copy
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Optional

from . import config, keystore, spend

log = logging.getLogger("ora.claude")

_RETRYABLE = {"overloaded", "server", "network"}
_TIMEOUT_NAMES = {"ReadTimeout", "ConnectTimeout", "PoolTimeout", "WriteTimeout", "TimeoutException"}
_NETWORK_NAMES = {"ConnectError", "ReadError", "WriteError", "RemoteProtocolError", "NetworkError",
                  "LocalProtocolError", "ProxyError", "UnsupportedProtocol"}

SPOKEN = {
    "no_key": "There's no Claude key saved yet.",
    "cap": "This month's Claude budget is used up.",
    "auth": "Claude turned down the API key.",
    "permission": "That key isn't allowed to use this Claude model.",
    "not_found": "Claude doesn't recognise the model name in settings.",
    "rate_limit": "Claude is rate limiting me right now.",
    "overloaded": "Claude is overloaded right now.",
    "server": "Claude had a server error.",
    "network": "I can't reach Claude right now.",
    "timeout": "Claude took too long to answer.",
    "bad_request": "Claude rejected the request.",
    "too_large": "That was too much to send to Claude.",
    "stream": "Claude's answer was cut off.",
    "disabled": "Asking Claude is switched off.",
    "empty": "Claude didn't send an answer back.",
    "run_cap": "This task hit its spending limit.",
}
MAX_CONTINUES = 2        # pause_turn: a long server-side search turn is resumed this many times at most


class ClaudeError(RuntimeError):
    def __init__(self, kind: str, detail: str = "", status: Optional[int] = None):
        self.kind, self.detail, self.status = kind, keystore.redact(detail)[:300], status
        super().__init__(f"{kind}{f' ({status})' if status else ''}: {self.detail}" if self.detail else kind)

    @property
    def spoken(self) -> str:
        return SPOKEN.get(self.kind, "Something went wrong reaching Claude.")


def _kind_for_status(status: int, etype: str = "") -> str:
    by_type = {"authentication_error": "auth", "permission_error": "permission", "not_found_error": "not_found",
               "rate_limit_error": "rate_limit", "overloaded_error": "overloaded", "api_error": "server",
               "invalid_request_error": "bad_request", "request_too_large": "too_large",
               "billing_error": "permission"}
    if etype in by_type:
        return by_type[etype]
    return {400: "bad_request", 401: "auth", 403: "permission", 404: "not_found", 413: "too_large",
            429: "rate_limit", 529: "overloaded"}.get(status, "server" if status >= 500 else "bad_request")


def _error_from_body(status: int, body: str) -> ClaudeError:
    etype, msg = "", body.strip()
    try:
        err = (json.loads(body) or {}).get("error") or {}
        etype, msg = str(err.get("type") or ""), str(err.get("message") or msg)
    except Exception:
        pass
    return ClaudeError(_kind_for_status(status, etype), msg, status)


def _transport_error(e: BaseException) -> ClaudeError:
    names = {c.__name__ for c in type(e).__mro__}
    if names & _TIMEOUT_NAMES or isinstance(e, asyncio.TimeoutError):
        return ClaudeError("timeout", type(e).__name__)
    return ClaudeError("network", f"{type(e).__name__}: {e}")


def _is_transport_error(e: BaseException) -> bool:
    names = {c.__name__ for c in type(e).__mro__}
    return bool(names & (_TIMEOUT_NAMES | _NETWORK_NAMES)) or isinstance(e, (asyncio.TimeoutError, OSError))


# ---- message shaping -------------------------------------------------------------
def normalize_messages(messages: list[dict]) -> tuple[list[dict], str]:
    """OpenAI-style history → Anthropic shape. Returns (messages, extra_system).
    System rows are lifted out; empty rows dropped; same-role runs merged; the
    list starts and ends with a user turn. A12: image blocks in a content list are
    kept (the row becomes [images…, text]); every other block keeps only its text."""
    sys_parts: list[str] = []
    out: list[dict] = []
    for m in messages or []:
        role = m.get("role")
        text = m.get("content")
        images: list[dict] = []
        if isinstance(text, list):          # already content blocks → text (+ A12 pictures)
            images = [b for b in text if isinstance(b, dict) and b.get("type") == "image"]
            text = "".join(b.get("text", "") for b in text if isinstance(b, dict) and b.get("type") == "text")
        text = (text or "").strip()
        if not text and not images:
            continue
        if role == "system":
            if text:
                sys_parts.append(text)
            continue
        if role not in ("user", "assistant"):
            continue
        if images and role == "user":
            content = list(images) + ([{"type": "text", "text": text}] if text else [])
        else:
            content = text
        if out and out[-1]["role"] == role:
            out[-1]["content"] = _merge_content(out[-1]["content"], content)
        else:
            out.append({"role": role, "content": content})
    while out and out[0]["role"] != "user":
        out.pop(0)
    while out and out[-1]["role"] != "user":
        out.pop()
    return out, "\n\n".join(sys_parts)


def _merge_content(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return (a + "\n\n" + b) if a and b else (a or b)
    blocks = lambda c: ([{"type": "text", "text": c}] if c else []) if isinstance(c, str) else list(c)
    return blocks(a) + blocks(b)


def content_chars(content) -> int:
    """Prompt size of one message for the pre-call cost check. A12: a picture counts as
    its token estimate (w × h / 750) in chars, not its base64 length."""
    if isinstance(content, str):
        return len(content)
    n = 0
    for b in content or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "image":
            n += int(image_tokens(b) * spend.CHARS_PER_TOKEN)
        else:
            n += len(b.get("text", "") or "")
    return n


def image_tokens(block: dict) -> int:
    """Anthropic's estimate for one base64 image block: ceil(w × h / 750); 1,600 if unreadable."""
    try:
        import base64 as _b64
        import io as _io
        import math as _m
        from PIL import Image
        w, h = Image.open(_io.BytesIO(_b64.b64decode(block["source"]["data"]))).size
        return int(_m.ceil(w * h / 750.0))
    except Exception:
        return 1600


@dataclass
class Search:
    """Yielded (instead of text) when Claude starts a web search (A7.1)."""
    n: int


HOLD_CHARS = 60          # text before a possible search is held this long, then spoken


@dataclass
class Result:
    model: str
    text: str = ""
    usage: Optional[spend.Usage] = None
    usd: float = 0.0
    ttft_ms: Optional[int] = None
    ms: int = 0
    stop_reason: str = ""
    ok: bool = False
    error: Optional[ClaudeError] = None
    cancelled: bool = False
    queries: list = None             # A7.1: what Claude searched for (logged, never spoken)
    dropped: str = ""                # pre-search text that was not spoken ("Let me look that up.")
    search_off: bool = False         # the console has web search disabled → retried without it
    continues: int = 0               # pause_turn resumptions
    trace: str = ""                  # compact event-type trace of the last request (logged when no text came back)
    marks: dict = None               # ms from call start: first thinking / search / results / text arrival


class ClaudeCall:
    """One streamed request. Iterate for text deltas; `result` is final after the loop
    (or after aclose() when a barge-in cuts it short)."""

    def __init__(self, client: "ClaudeClient", messages: list[dict], system: str, model: str,
                 max_tokens: int, purpose: str, temperature: Optional[float], tools: Optional[list] = None):
        self.client, self.system, self.model = client, system, model
        self.tools = list(tools) if tools else None
        self.effort = (getattr(config, "A7_EFFORT", "") or "").strip().lower() or None
        self.max_tokens, self.purpose, self.temperature = max_tokens, purpose, temperature
        self.messages, extra = normalize_messages(messages)
        if extra:
            self.system = (system + "\n\n" + extra).strip() if system else extra
        self.result = Result(model=model, queries=[], marks={})
        self._extra: list[dict] = []      # paused assistant turns echoed back unchanged (pause_turn)
        self._blocks: list[dict] = []     # content blocks of the request in flight, rebuilt from the stream
        self._gen: Optional[AsyncIterator[str]] = None

    def __aiter__(self):
        if self._gen is None:
            self._gen = self._run()
        return self._gen

    async def aclose(self) -> None:
        if self._gen is not None:
            await self._gen.aclose()           # type: ignore[attr-defined]

    def body(self) -> dict:
        b = {"model": self.model, "max_tokens": int(self.max_tokens), "stream": True,
             "messages": self.messages + self._extra}
        if self.system:
            b["system"] = self.system
        if self.temperature is not None:
            b["temperature"] = float(self.temperature)
        if self.tools:
            b["tools"] = self.tools
        if self.effort:
            b["output_config"] = {"effort": self.effort}
        return b

    def max_searches(self) -> int:
        for t in self.tools or []:
            if str(t.get("type", "")).startswith("web_search"):
                return int(t.get("max_uses") or 5)
        return 0

    def prompt_chars(self) -> int:
        return len(self.system or "") + sum(content_chars(m["content"]) for m in self.messages)

    async def _run(self) -> AsyncIterator[str]:
        c, r = self.client, self.result
        t0 = c.clock()
        usage = spend.Usage()
        pieces: list[str] = []
        reached = False
        try:
            if not self.messages:
                raise ClaudeError("bad_request", "nothing to ask")
            key = c.key()
            if not key:
                raise ClaudeError("no_key", "no Anthropic key in Credential Manager (Tune › Brain)")
            est = spend.worst_case(self.model, self.prompt_chars(), self.max_tokens, self.max_searches())
            v = c.ledger.check(est)
            if not v.ok:
                raise ClaudeError("cap", v.reason)
            headers = {"x-api-key": key, "anthropic-version": config.A7_API_VERSION,
                       "content-type": "application/json", "accept": "text/event-stream"}
            url = config.A7_API_URL.rstrip("/") + "/v1/messages"
            attempt = 0
            while True:
                attempt += 1
                inner = self._once(url, headers, usage, t0)
                try:
                    reached = True
                    async for piece in inner:
                        if isinstance(piece, str):
                            pieces.append(piece)
                        yield piece
                    if r.stop_reason == "pause_turn" and r.continues < MAX_CONTINUES and self._blocks:
                        r.continues += 1
                        self._extra.append({"role": "assistant", "content": self._blocks})
                        log.info("claude: pause_turn — resuming the search turn (%d/%d)", r.continues, MAX_CONTINUES)
                        attempt = 0
                        continue
                    break
                except ClaudeError as e:
                    await inner.aclose()
                    if (e.kind == "bad_request" and self.tools and not pieces and not r.search_off
                            and "web search" in (e.detail or "").lower()):
                        log.warning("claude: web search is disabled for this Anthropic org — asking without it")
                        self.tools, r.search_off = None, True
                        continue
                    if (e.kind == "bad_request" and self.effort and not pieces
                            and any(w in (e.detail or "").lower() for w in ("effort", "output_config"))):
                        log.warning("claude: model rejected effort=%s — asking without it", self.effort)
                        self.effort = None
                        continue
                    if e.kind in _RETRYABLE and attempt == 1 and not pieces:
                        log.info("claude: %s on attempt 1 — retrying once", e.kind)
                        await asyncio.sleep(c.retry_delay)
                        continue
                    raise
                finally:
                    await inner.aclose()          # closes the HTTP stream now, not at GC (barge-in)
            if not pieces:
                raise ClaudeError("empty", f"no text came back (stop_reason {r.stop_reason or '?'}; events {r.trace})")
            r.ok = True
        except GeneratorExit:
            r.cancelled = True
            raise
        except asyncio.CancelledError:
            r.cancelled = True
            raise
        except ClaudeError as e:
            r.error = e
            raise
        except Exception as e:                                  # parse bugs etc. — never leak a bare traceback upward
            r.error = ClaudeError("stream", f"{type(e).__name__}: {e}")
            raise r.error from e
        finally:
            r.text = "".join(pieces)
            r.ms = int((c.clock() - t0) * 1000)
            if reached:
                if not r.ok and r.queries and not usage.web_search_requests:
                    usage.web_search_requests = len(r.queries)
                    usage.estimated = True
                if not r.ok and pieces and usage.output_tokens <= 1:
                    usage.output_tokens = spend.estimate_tokens(len(r.text))
                    usage.estimated = True
                r.usage = usage
                note = "cancelled" if r.cancelled else (r.error.kind if r.error else "")
                r.usd = c.ledger.record(model=self.model, usage=usage, purpose=self.purpose, ms=r.ms,
                                        ok=r.ok, note=note)
            c.log_call(self, r)

    async def _once(self, url: str, headers: dict, usage: spend.Usage, t0: float) -> AsyncIterator[str]:
        c, r = self.client, self.result
        total = usage
        usage = spend.Usage()                    # this request only; summed into the call's total at the end
        self._blocks = []
        r.stop_reason = ""
        trace: dict = {}
        try:
            async with c.http().stream("POST", url, headers=headers, json=self.body()) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise _error_from_body(resp.status_code, body)
                stopped = False
                # Only text that could be a pre-search preamble ("I'll look that up.") is held: before the
                # first search and before any text was released. Everything after streams straight out.
                hold = bool(self.tools) and not r.queries and r.ttft_ms is None
                held: list[str] = []
                held_n = 0
                pending = False                  # a finished short text block waiting on what comes next
                blocks: dict = {}

                def flush():
                    nonlocal held, held_n, pending
                    out, held, held_n, pending = held, [], 0, False
                    return out
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload:
                        continue
                    try:
                        ev = json.loads(payload)
                    except Exception:
                        continue
                    t = ev.get("type")
                    key = t if t != "content_block_delta" else "delta:" + str((ev.get("delta") or {}).get("type"))
                    if t == "content_block_start":
                        key = "start:" + str((ev.get("content_block") or {}).get("type"))
                    trace[key] = trace.get(key, 0) + 1
                    blk = self._blocks[-1] if self._blocks else None
                    if t == "content_block_delta" and blk is not None:      # rebuild the assistant turn (pause_turn echo)
                        d0 = ev.get("delta") or {}
                        if d0.get("type") == "text_delta":
                            blk["text"] = blk.get("text", "") + (d0.get("text") or "")
                        elif d0.get("type") == "citations_delta" and d0.get("citation"):
                            blk.setdefault("citations", []).append(d0["citation"])
                        elif d0.get("type") == "input_json_delta":
                            blk["_json"] = blk.get("_json", "") + (d0.get("partial_json") or "")
                        elif d0.get("type") == "signature_delta":
                            blk["signature"] = blk.get("signature", "") + (d0.get("signature") or "")
                        elif d0.get("type") == "thinking_delta":
                            blk["thinking"] = blk.get("thinking", "") + (d0.get("thinking") or "")
                    elif t == "content_block_stop" and blk is not None and "_json" in blk:
                        try:
                            blk["input"] = json.loads(blk.pop("_json") or "{}")
                        except Exception:
                            blk["input"] = {}
                    now_ms = int((c.clock() - t0) * 1000)
                    if key == "start:thinking":
                        r.marks.setdefault("think", now_ms)
                    elif key == "start:server_tool_use":
                        r.marks.setdefault("search", now_ms)
                    elif key == "start:web_search_tool_result":
                        r.marks.setdefault("results", now_ms)
                    elif key == "delta:text_delta":
                        r.marks.setdefault("text", now_ms)
                    if t == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta" and d.get("text"):
                            if hold:
                                held.append(d["text"]); held_n += len(d["text"])
                                if held_n < HOLD_CHARS:
                                    continue
                                hold = False                 # long enough: it's the answer, not a preamble
                                out = flush()
                            else:
                                out = [d["text"]]
                            for piece in out:
                                if r.ttft_ms is None:
                                    r.ttft_ms = int((c.clock() - t0) * 1000)
                                yield piece
                        elif d.get("type") == "input_json_delta":
                            b = blocks.get(ev.get("index"))
                            if b is not None:
                                b["json"] += d.get("partial_json") or ""
                    elif t == "content_block_start":
                        cb = ev.get("content_block") or {}
                        ctype = cb.get("type")
                        self._blocks.append(json.loads(json.dumps(cb)))
                        blocks[ev.get("index")] = {"type": ctype, "json": ""}
                        if ctype == "server_tool_use":
                            if held:
                                r.dropped += "".join(flush())
                            pending = False
                            r.queries.append("")
                            yield Search(len(r.queries))
                        elif ctype == "text":
                            if pending:
                                for piece in flush():
                                    if r.ttft_ms is None:
                                        r.ttft_ms = int((c.clock() - t0) * 1000)
                                    yield piece
                            hold = bool(self.tools) and not r.queries and r.ttft_ms is None
                    elif t == "content_block_stop":
                        b = blocks.get(ev.get("index")) or {}
                        if b.get("type") == "server_tool_use":
                            try:
                                q = (json.loads(b["json"] or "{}") or {}).get("query", "")
                            except Exception:
                                q = b.get("json", "")[:120]
                            if r.queries:
                                r.queries[-1] = str(q)[:200]
                        elif b.get("type") == "text" and held:
                            pending = True               # decide when the next block starts
                    elif t == "message_start":
                        msg = ev.get("message") or {}
                        usage.merge(msg.get("usage") or {})
                        if msg.get("model"):
                            r.model = msg["model"]
                    elif t == "message_delta":
                        usage.merge(ev.get("usage") or {})
                        r.stop_reason = str((ev.get("delta") or {}).get("stop_reason") or r.stop_reason)
                    elif t == "message_stop":
                        for piece in flush():
                            if r.ttft_ms is None:
                                r.ttft_ms = int((c.clock() - t0) * 1000)
                            yield piece
                        stopped = True
                        break
                    elif t == "error":
                        err = ev.get("error") or {}
                        raise ClaudeError(_kind_for_status(500, str(err.get("type") or "")),
                                          str(err.get("message") or "stream error"))
                if not stopped:
                    raise ClaudeError("stream", "stream ended without message_stop")
        except ClaudeError:
            raise
        except (GeneratorExit, asyncio.CancelledError):
            raise
        except Exception as e:
            if _is_transport_error(e):
                raise _transport_error(e) from e
            raise
        finally:
            total.add(usage)
            r.trace = ",".join(f"{k}×{v}" for k, v in trace.items() if k not in ("ping",))
            for b in self._blocks:
                b.pop("_json", None)
                if b.get("type") == "text" and not b.get("citations"):
                    b.pop("citations", None)


# ---- A6: non-streaming tool loop (agents) ----------------------------------------
@dataclass
class Reply:
    """One `create()` call: the assistant's content blocks exactly as sent (thinking +
    signatures included, so they can be echoed back on the next step)."""
    model: str
    content: list = field(default_factory=list)
    stop_reason: str = ""
    usage: Optional[spend.Usage] = None
    usd: float = 0.0
    ms: int = 0
    ok: bool = False
    error: Optional[ClaudeError] = None
    cancelled: bool = False
    continues: int = 0
    effort_off: bool = False

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if isinstance(b, dict) and b.get("type") == "text").strip()

    @property
    def tool_uses(self) -> list[dict]:
        """Client tool calls only (server tools like web_search run at Anthropic)."""
        return [b for b in self.content if isinstance(b, dict) and b.get("type") == "tool_use"]


def _cached(system: str, tools: Optional[list], messages: list[dict], cache: bool) -> tuple:
    """cache_control on system, the last tool and the last message block (3 of the 4 breakpoints).
    Never mutates the caller's lists."""
    sys_out = [{"type": "text", "text": system}] if system else None
    tools_out = copy.deepcopy(tools) if tools else None
    msgs = list(messages)
    if not cache:
        return sys_out, tools_out, msgs
    eph = {"type": "ephemeral"}
    if sys_out:
        sys_out[-1]["cache_control"] = dict(eph)
    if tools_out:
        tools_out[-1]["cache_control"] = dict(eph)
    if msgs:
        last = copy.deepcopy(msgs[-1])
        c = last.get("content")
        if isinstance(c, str):
            c = [{"type": "text", "text": c}] if c else []
        if c and isinstance(c[-1], dict) and c[-1].get("type") in ("text", "tool_result", "image", "document"):
            c[-1]["cache_control"] = dict(eph)
        last["content"] = c
        msgs[-1] = last
    return sys_out, tools_out, msgs


class ClaudeClient:
    def __init__(self, *, http=None, ledger: Optional[spend.Ledger] = None,
                 key: Optional[Callable[[], Optional[str]]] = None,
                 clock: Callable[[], float] = time.monotonic, retry_delay: float = 0.6):
        self._http = http
        self._ledger = ledger
        self.key = key or keystore.get_api_key
        self.clock = clock
        self.retry_delay = retry_delay

    @property
    def ledger(self) -> spend.Ledger:
        return self._ledger or spend.ledger()

    def http(self):
        if self._http is None:
            import httpx
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=config.A7_CONNECT_TIMEOUT_S, read=config.A7_TIMEOUT_S,
                                      write=10.0, pool=5.0),
                limits=httpx.Limits(max_keepalive_connections=2, max_connections=4, keepalive_expiry=120.0),
            )
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and hasattr(self._http, "aclose"):
            try:
                await self._http.aclose()
            except Exception:
                pass
        self._http = None

    def call(self, messages: list[dict], *, system: str = "", model: Optional[str] = None,
             max_tokens: Optional[int] = None, purpose: str = "escalate",
             temperature: Optional[float] = None, tools: Optional[list] = None) -> ClaudeCall:
        return ClaudeCall(self, messages, system, model or config.A7_MODEL,
                          int(max_tokens or config.A7_MAX_TOKENS), purpose, temperature, tools)

    async def ask(self, messages: list[dict], **kw) -> Result:
        """Non-streaming convenience (collects the stream)."""
        call = self.call(messages, **kw)
        async for _ in call:
            pass
        return call.result

    async def create(self, messages: list[dict], *, system: str = "", tools: Optional[list] = None,
                     model: Optional[str] = None, max_tokens: Optional[int] = None, purpose: str = "agent",
                     cache: bool = True, effort: Optional[str] = None,
                     budget: Optional[spend.RunTally] = None) -> Reply:
        """A6 agent step: one non-streaming Messages call with tools. `messages` are Anthropic-shaped
        (content blocks kept as-is). Gates: key → per-run tally (if given) → monthly ledger, all on the
        worst case. Every request that reaches the network is written to the ledger once (usage summed
        over pause_turn resumptions). Raises ClaudeError; the Reply is attached as `e.reply`."""
        model = model or getattr(config, "AGENT_MODEL", config.A7_MODEL)
        max_tokens = int(max_tokens or getattr(config, "AGENT_MAX_TOKENS", 4096))
        effort = (effort if effort is not None else getattr(config, "AGENT_EFFORT", "")) or None
        r = Reply(model=model)
        usage = spend.Usage()
        t0 = self.clock()
        reached = False
        extra: list[dict] = []
        sys_b, tools_b, msgs = _cached(system, tools, messages, cache)
        searches = 0
        for t in tools or []:
            if str(t.get("type", "")).startswith("web_search"):
                searches += int(t.get("max_uses") or 5)
        prompt_chars = len(system or "") + len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools or []))
        try:
            if not messages:
                raise ClaudeError("bad_request", "nothing to send")
            key = self.key()
            if not key:
                raise ClaudeError("no_key", "no Anthropic key in Credential Manager (Tune › Brain)")
            est = spend.worst_case(model, prompt_chars, max_tokens, searches)
            if budget is not None:
                bv = budget.check(est)
                if not bv.ok:
                    raise ClaudeError("run_cap", bv.reason)
            v = self.ledger.check(est)
            if not v.ok:
                raise ClaudeError("cap", v.reason)
            headers = {"x-api-key": key, "anthropic-version": config.A7_API_VERSION,
                       "content-type": "application/json"}
            url = config.A7_API_URL.rstrip("/") + "/v1/messages"
            attempt = 0
            while True:
                attempt += 1
                body = {"model": model, "max_tokens": max_tokens, "messages": msgs + extra}
                if sys_b:
                    body["system"] = sys_b
                if tools_b:
                    body["tools"] = tools_b
                if effort:
                    body["output_config"] = {"effort": effort}
                try:
                    reached = True
                    resp = await self.http().post(url, headers=headers, json=body)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    ce = _transport_error(e) if _is_transport_error(e) else ClaudeError("server", f"{type(e).__name__}: {e}")
                    if ce.kind in _RETRYABLE and attempt == 1:
                        log.info("claude %s: %s on attempt 1 — retrying once", purpose, ce.kind)
                        await asyncio.sleep(self.retry_delay)
                        continue
                    raise ce from e
                status = int(getattr(resp, "status_code", 0) or 0)
                if status != 200:
                    txt = resp.text if isinstance(getattr(resp, "text", ""), str) else ""
                    e = _error_from_body(status, txt)
                    if e.kind == "bad_request" and effort and any(w in (e.detail or "").lower() for w in ("effort", "output_config")):
                        log.warning("claude %s: model rejected effort=%s — sending without it", purpose, effort)
                        effort, r.effort_off = None, True
                        continue
                    if e.kind in _RETRYABLE and attempt == 1:
                        log.info("claude %s: %s on attempt 1 — retrying once", purpose, e.kind)
                        await asyncio.sleep(self.retry_delay)
                        continue
                    raise e
                try:
                    data = resp.json()
                except Exception as e:
                    raise ClaudeError("stream", f"unreadable reply: {type(e).__name__}") from e
                if isinstance(data, dict) and data.get("type") == "error":
                    raise _error_from_body(500, json.dumps(data))
                u = spend.Usage()
                u.merge(data.get("usage") or {})
                usage.add(u)
                content = [b for b in (data.get("content") or []) if isinstance(b, dict)]
                r.stop_reason = str(data.get("stop_reason") or "")
                if r.stop_reason == "pause_turn" and r.continues < MAX_CONTINUES:
                    r.continues += 1
                    extra.append({"role": "assistant", "content": content})
                    log.info("claude %s: pause_turn — resuming (%d/%d)", purpose, r.continues, MAX_CONTINUES)
                    attempt = 0
                    continue
                # paused server-tool blocks + the final turn read as one assistant message
                r.content = [b for m in extra for b in m["content"]] + content
                break
            r.ok = True
            return r
        except asyncio.CancelledError:
            r.cancelled = True
            raise
        except ClaudeError as e:
            r.error = e
            e.reply = r
            raise
        except Exception as e:
            r.error = ClaudeError("stream", f"{type(e).__name__}: {e}")
            r.error.reply = r
            raise r.error from e
        finally:
            r.ms = int((self.clock() - t0) * 1000)
            if reached:
                if usage.input_tokens == 0 and not r.ok:
                    # cut off before usage came back — bill the prompt estimate so the cap stays honest
                    usage.input_tokens, usage.estimated = spend.estimate_tokens(prompt_chars), True
                r.usage = usage
                note = "cancelled" if r.cancelled else (r.error.kind if r.error else "")
                r.usd = self.ledger.record(model=model, usage=usage, purpose=purpose, ms=r.ms, ok=r.ok, note=note)
                if budget is not None:
                    budget.add(r.usd)
            self.log_reply(purpose, r)

    def log_reply(self, purpose: str, r: Reply) -> None:
        """One line per agent step — sizes, stop reason and money; never content or the key."""
        mtd = self.ledger.summary()
        u = r.usage
        tok = (f"in {u.input_tokens} / out {u.output_tokens} / cache r {u.cache_read_input_tokens} "
               f"w {u.cache_creation_input_tokens}{' (est)' if u.estimated else ''} tok") if u else "no usage"
        state = "ok" if r.ok else ("cancelled" if r.cancelled else f"FAILED {r.error.kind if r.error else '?'}")
        msg = (f"claude {purpose} {r.model}: {state} — {len(r.tool_uses)} tool call(s), {len(r.text)} chars, "
               f"stop {r.stop_reason or '-'}, {r.ms} ms, {tok}, ${r.usd:.4f} "
               f"(month ${mtd['usd']:.2f} of ${mtd['cap']:.2f})")
        if r.continues:
            msg += f", resumed {r.continues}×"
        if r.error and not r.ok:
            msg += f" — {r.error}"
        (log.info if r.ok or r.cancelled else log.warning)(msg)

    async def verify_key(self, key: Optional[str] = None) -> dict:
        """Free check (GET /v1/models) for Tune › Brain's key field. Never raises."""
        key = key or self.key()
        if not key:
            return {"ok": False, "kind": "no_key", "spoken": SPOKEN["no_key"]}
        headers = {"x-api-key": key, "anthropic-version": config.A7_API_VERSION}
        url = config.A7_API_URL.rstrip("/") + "/v1/models"
        try:
            resp = await self.http().get(url, headers=headers, params={"limit": 20})
            if resp.status_code != 200:
                e = _error_from_body(resp.status_code, resp.text if isinstance(resp.text, str) else "")
                return {"ok": False, "kind": e.kind, "status": resp.status_code, "detail": e.detail, "spoken": e.spoken}
            ids = [m.get("id") for m in (resp.json().get("data") or []) if isinstance(m, dict)]
            return {"ok": True, "models": ids, "model_listed": config.A7_MODEL in ids}
        except Exception as e:
            ce = _transport_error(e) if _is_transport_error(e) else ClaudeError("server", f"{type(e).__name__}: {e}")
            return {"ok": False, "kind": ce.kind, "detail": ce.detail, "spoken": ce.spoken}

    def log_call(self, call: ClaudeCall, r: Result) -> None:
        """One line per call — lengths and money, never content or the key."""
        mtd = self.ledger.summary()
        u = r.usage
        tok = f"in {u.input_tokens} / out {u.output_tokens}{' (est)' if u.estimated else ''} tok" if u else "no usage"
        if call.tools is not None or r.search_off or (u and u.web_search_requests):
            tok += f", searches {u.web_search_requests if u else 0}"
            if r.queries:
                tok += " (" + "; ".join(repr(q[:60]) for q in r.queries) + ")"
            if r.search_off:
                tok += " [web search disabled in the Anthropic console]"
        state = "ok" if r.ok else ("cancelled" if r.cancelled else f"FAILED {r.error.kind if r.error else '?'}")
        msg = (f"claude {call.purpose} {r.model}: {state} — q {call.prompt_chars()} chars → {len(r.text)} chars, "
               f"ttft {r.ttft_ms if r.ttft_ms is not None else '-'} ms, total {r.ms} ms, {tok}, "
               f"${r.usd:.4f} (month ${mtd['usd']:.2f} of ${mtd['cap']:.2f})")
        msg += f", stop {r.stop_reason or '-'}" + (f", resumed {r.continues}×" if r.continues else "")
        if r.marks:
            names = (("think", "think"), ("search", "search"), ("results", "results"), ("text", "text"))
            msg += ", timeline " + " · ".join(f"{label} {r.marks[k] / 1000:.1f}s" for k, label in names if k in r.marks)
        if r.error and not r.ok:
            msg += f" — {r.error}"
        elif not r.text:
            msg += f" — events {r.trace}"
        (log.info if r.ok or r.cancelled else log.warning)(msg)
