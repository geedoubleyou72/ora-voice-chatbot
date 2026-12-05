"""
A10 L2 — episodes. One dated summary per session (title, summary, topics,
decisions, open threads), written by the local brain (Ollama / LM Studio), plus the
profile lines it learned from what Grant said (each must cite the exchange it
came from and share words with it, or it is dropped — anti-invention).

Runs only while ORA is idle and yields to Grant: the moment he starts talking
(or a turn starts) the in-flight brain request is cancelled and the
session goes back in the queue. Order: past sessions without an episode, or
whose episode is older than their last turn, newest first (the backfill of
every old session happens this way, a few seconds each, whenever ORA is
idle); then the live session once it has been quiet for EPISODE_LIVE_IDLE_S.

Sessions under EPISODE_MIN_TURNS exchanges get a plain episode built without
the LLM so the timeline is complete.

Nothing here may raise into the voice loop.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Callable, List, Optional, Sequence

from . import config, profile
from .llm import server_name

log = logging.getLogger("ora.episodes")

SYSTEM = """You write the long-term memory of ORA, a voice assistant, from one conversation between ORA and its user, Grant.
Return ONE JSON object and nothing else:
{"title": "...", "summary": "...", "topics": ["..."], "decisions": ["..."], "open_threads": ["..."],
 "learned": [{"section": "...", "fact": "...", "turn": 0}]}
- title: at most 8 words, what the conversation was about.
- summary: 1-4 plain sentences in third person ("Grant asked ... ORA ..."). Concrete names, numbers and outcomes. No filler.
- topics: 1-6 short noun phrases. decisions: things Grant decided or settled. open_threads: things left unfinished or promised for later. Use [] when there are none.
- learned: durable facts about Grant or standing instructions for ORA that GRANT HIMSELF SAID in this conversation. Each one:
  section = one of: SECTIONS
  fact = a short fragment without his name ("Drives a 2007 sedan", "Keep answers under two sentences").
  turn = the [number] of the exchange where Grant said it.
  Never guess or infer: no health conditions, moods, feelings, beliefs or personality he did not state himself.
  Nothing ORA said, nothing temporary (what he is doing right now), nothing already obvious. [] when there is nothing.
  At most LEARNEDMAX learned lines — the most durable ones.
Output only the JSON."""

_NUM = re.compile(r"^\[(\d+)\]")


class EpisodeError(Exception):
    pass


# ============================================================== transcript ===
def transcript(turns: Sequence[dict], budget: int) -> str:
    """Numbered exchanges, each trimmed; if still over budget keep the first
    third and the newest two thirds with a marker between."""
    def fmt(i: int, t: dict, u: int, a: int) -> str:
        user = re.sub(r"\s+", " ", t.get("user") or "").strip()
        bot = re.sub(r"\s+", " ", t.get("assistant") or "").strip()
        user = user if len(user) <= u else user[:u] + "…"
        bot = bot if len(bot) <= a else bot[:a] + "…"
        return f"[{i}] Grant: {user}\n    ORA: {bot}"

    lines = [fmt(i + 1, t, 400, 260) for i, t in enumerate(turns)]
    if sum(len(x) + 1 for x in lines) <= budget:
        return "\n".join(lines)
    lines = [fmt(i + 1, t, 240, 120) for i, t in enumerate(turns)]
    if sum(len(x) + 1 for x in lines) <= budget:
        return "\n".join(lines)
    head, tail, used = [], [], 0
    for x in lines:                                      # first third of the budget from the start
        if used + len(x) + 1 > budget // 3:
            break
        head.append(x); used += len(x) + 1
    for x in reversed(lines[len(head):]):                # the rest from the end
        if used + len(x) + 1 > budget:
            break
        tail.insert(0, x); used += len(x) + 1
    skipped = len(lines) - len(head) - len(tail)
    return "\n".join(head + ([f"[… {skipped} exchange(s) omitted …]"] if skipped else []) + tail)


def parse_json(text: str) -> Optional[dict]:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        d = json.loads(s[a:b + 1])
    except Exception:
        try:                                             # trailing commas — the usual 8B slip
            d = json.loads(re.sub(r",\s*([}\]])", r"\1", s[a:b + 1]))
        except Exception:
            return None
    return d if isinstance(d, dict) else None


def _items(v, n: int = 8) -> List[str]:
    if isinstance(v, str):
        v = [x for x in re.split(r"[;\n]", v)]
    if not isinstance(v, list):
        return []
    out = []
    for x in v:
        x = re.sub(r"\s+", " ", str(x or "")).strip().strip("-•").strip()
        if x and x.lower() not in ("none", "n/a", "nothing") and x not in out:
            out.append(x[:200])
    return out[:n]


def grounded(fact: str, said: str) -> bool:
    """A learned line must share at least one real word (4+ letters) with what
    Grant actually said in the cited exchange."""
    fw = {w for w in profile.words(fact) if len(w) >= 4}
    sw = set(profile.words(said))
    sw |= {w[:-1] for w in sw if w.endswith("e")} | {w + "e" for w in sw}
    return bool(fw & sw) or bool({w[:5] for w in fw} & {w[:5] for w in sw if len(w) >= 5})


def learned(data: dict, turns: Sequence[dict]) -> List[dict]:
    """Validated candidates → [{section, fact, turn_id}]."""
    out = []
    for c in (data.get("learned") or [])[:int(getattr(config, "EPISODE_LEARNED_MAX", 8))]:
        if not isinstance(c, dict):
            continue
        fact = re.sub(r"\s+", " ", str(c.get("fact") or "")).strip().rstrip(".")
        sec = profile.canon(str(c.get("section") or ""))
        try:
            n = int(c.get("turn"))
        except Exception:
            n = 0
        if not fact or len(fact) > 160 or sec not in profile.LEARNABLE or not (1 <= n <= len(turns)):
            log.debug("episodes: dropped learned %r (section %r, turn %r)", fact, sec, c.get("turn"))
            continue
        if not grounded(fact, turns[n - 1].get("user") or ""):
            log.info("episodes: dropped ungrounded line %r (turn %d said %r)", fact, n, (turns[n - 1].get("user") or "")[:60])
            continue
        out.append({"section": sec, "fact": fact, "turn_id": turns[n - 1].get("id")})
    return out


def plain_episode(turns: Sequence[dict]) -> dict:
    """No-LLM episode for a 1–2 exchange session."""
    first = re.sub(r"\s+", " ", turns[0].get("user") or "").strip()
    title = " ".join(first.split()[:8]) or "Short exchange"
    bits = [f"Grant said: \"{(t.get('user') or '').strip()[:160]}\"" for t in turns]
    return {"title": title, "summary": " ".join(bits)[:500], "topics": [], "decisions": [], "open_threads": [],
            "learned": []}


async def ask(llm, msgs: list, max_tokens: int, temperature: float, timeout: float, *,
              response_format: Optional[dict] = None, meta: Optional[dict] = None) -> str:
    """Streamed, so cancelling (Grant spoke) closes the stream and LM Studio
    stops generating at its next token. Falls back to a one-shot call.
    O4 #4: `meta` receives finish_reason ("length" = cut off at max_tokens)."""
    extra = {}
    if response_format:
        extra["response_format"] = response_format
    if meta is not None:
        meta.setdefault("finish_reason", "")
        extra["meta"] = meta
    if not hasattr(llm, "stream_chat"):
        return await llm.complete(msgs, max_tokens=max_tokens, temperature=temperature, timeout=timeout, **extra)

    async def run() -> str:
        out = ""
        async for delta in llm.stream_chat(msgs, max_tokens=max_tokens, temperature=temperature, **extra):
            out += delta
            if len(out) > 12000:                      # runaway model — take what we have
                if meta is not None:
                    meta["finish_reason"] = "length"
                break
        return out
    return await asyncio.wait_for(run(), timeout)


def schema() -> dict:
    """LM Studio structured output for an episode (O4 #4): the reply is always a
    complete, parseable object and `learned` can't run past EPISODE_LEARNED_MAX."""
    lst = lambda n: {"type": "array", "items": {"type": "string"}, "maxItems": n}
    return {"type": "json_schema", "json_schema": {"name": "episode", "strict": True, "schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string"}, "summary": {"type": "string"},
            "topics": lst(6), "decisions": lst(8), "open_threads": lst(8),
            "learned": {"type": "array", "maxItems": int(getattr(config, "EPISODE_LEARNED_MAX", 8)), "items": {
                "type": "object",
                "properties": {"section": {"type": "string", "enum": list(profile.LEARNABLE)},
                               "fact": {"type": "string"}, "turn": {"type": "integer"}},
                "required": ["section", "fact", "turn"]}}},
        "required": ["title", "summary", "topics", "decisions", "open_threads", "learned"]}}}


_SCHEMA = {"off": False}      # LM Studio refused response_format once → plain JSON for this run

SHORTER = ("Your last reply was cut off before the JSON ended. Reply again with ONLY the JSON object, "
           "shorter: summary at most 2 sentences, at most 3 items per list, at most 4 learned lines.")


async def summarize(llm, turns: Sequence[dict]) -> dict:
    """One LLM call (+1 retry on unparsable output) → episode dict. Raises EpisodeError."""
    sys_prompt = (SYSTEM.replace("SECTIONS", ", ".join(profile.LEARNABLE))
                  .replace("LEARNEDMAX", str(int(getattr(config, "EPISODE_LEARNED_MAX", 8)))))
    text = transcript(turns, int(getattr(config, "EPISODE_INPUT_CHARS", 7000)))
    base = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "CONVERSATION:\n" + text}]
    msgs = base
    max_tokens = int(getattr(config, "EPISODE_MAX_TOKENS", 2000))
    timeout = float(getattr(config, "EPISODE_TIMEOUT_S", 120))
    raw, finish = "", ""
    for attempt in range(2):
        meta: dict = {}
        use_schema = bool(getattr(config, "EPISODE_JSON_SCHEMA", True)) and not _SCHEMA["off"]
        try:
            raw = await ask(llm, msgs, max_tokens, 0.2, timeout,
                            response_format=schema() if use_schema else None, meta=meta)
        except RuntimeError as exc:
            if not (use_schema and re.match(r"(LM Studio|Ollama) (400|500)\b", str(exc))):
                raise
            _SCHEMA["off"] = True                        # older server / model without grammar support
            log.info("episodes: %s refused the JSON schema (%s) — plain JSON from now on",
                     str(exc).split(" 4", 1)[0].split(" 5", 1)[0], str(exc)[:120])
            meta = {}
            raw = await ask(llm, msgs, max_tokens, 0.2, timeout, meta=meta)
        finish = meta.get("finish_reason", "")
        data = parse_json(raw)
        if data and (data.get("summary") or data.get("title")):
            return data
        if finish == "length":
            # cut off: re-ask from the start for a shorter object (temp 0 just truncated again)
            log.info("episodes: reply cut off at %d tokens — asking for a shorter one", max_tokens)
            msgs = base + [{"role": "user", "content": SHORTER}]
        else:
            msgs = base + [{"role": "assistant", "content": raw[:2000]},
                           {"role": "user", "content": "That was not valid JSON. Reply with ONLY the JSON object."}]
    if not raw.strip():
        raise EpisodeError("empty reply (a thinking model may have spent the token budget reasoning)")
    if finish == "length":
        raise EpisodeError(f"reply cut off at {max_tokens} tokens twice: {raw[:120]!r}")
    raise EpisodeError(f"unparsable reply: {raw[:120]!r}")


def _unreachable(exc: BaseException) -> bool:
    """The brain's server (Ollama / LM Studio) isn't answering or refused (no model loaded / pulled …)
    — vs. a problem with one session's data."""
    if isinstance(exc, (asyncio.TimeoutError, ConnectionError, OSError, TimeoutError)):
        return True
    name = type(exc).__name__
    if name in ("ConnectError", "ConnectTimeout", "ReadTimeout", "RemoteProtocolError", "PoolTimeout", "ReadError"):
        return True
    if type(exc).__name__ == "BrainDown":
        return True                                                                   # A18: Ollama not running
    return isinstance(exc, RuntimeError) and str(exc).startswith(("LM Studio ", "Ollama "))  # HTTP error from the server itself


# ================================================================== worker ===
class EpisodeWorker:
    """Background builder. `turn_active()` → a turn is running; `idle_for()` →
    seconds since Grant last did anything (inf with no client)."""

    def __init__(self, llm, memory_mod, *, turn_active: Callable[[], bool], idle_for: Callable[[], float]):
        self.llm = llm
        self.mem = memory_mod
        self.turn_active = turn_active
        self.idle_for = idle_for
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.task: Optional[asyncio.Task] = None
        self.job: Optional[asyncio.Task] = None
        self.job_sid = ""
        self.stopping = False
        self.failed: dict = {}            # session → failures this run (2 → leave it for next launch)
        self.built = 0
        self.yields = 0
        self.kick = asyncio.Event()
        self.last_live_built = 0           # live-session turn count at its last episode
        self.down_streak = 0               # consecutive "LM Studio unreachable" failures

    # ---- control
    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.task = loop.create_task(self._run(), name="ora-episodes")

    async def stop(self) -> None:
        self.stopping = True
        for t in (self.job, self.task):
            if t and not t.done():
                t.cancel()
        for t in (self.job, self.task):
            if t:
                try:
                    await t
                except BaseException:
                    pass

    def yield_now(self, why: str = "speech") -> None:
        """Grant needs the GPU — cancel the in-flight build (thread-safe)."""
        job, loop = self.job, self.loop
        if job is None or job.done() or loop is None:
            return
        self.yields += 1
        log.info("episodes: yielding %s to Grant (%s) — requeued", self.job_sid, why)
        try:
            loop.call_soon_threadsafe(job.cancel)
        except RuntimeError:
            pass

    def status(self) -> dict:
        """D4 step 3: Memory tab "Building memory n / m" — what the worker is doing right now."""
        return {"building": bool(self.job is not None and not self.job.done()), "paused": self.busy(),
                "built": self.built, "lm_down": self.down_streak > 0, "server": server_name(self.llm),
                "skipped": sum(1 for v in self.failed.values() if v >= 2)}

    def busy(self) -> bool:
        try:
            return bool(self.turn_active()) or self.idle_for() < float(getattr(config, "EPISODE_IDLE_S", 20))
        except Exception:
            return True

    # ---- loop
    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self.stopping and self.mem.archive_db() is None:       # archive opens in an executor at boot
            await asyncio.sleep(1.0)
        if self.stopping:
            return
        db = self.mem.archive_db()
        await loop.run_in_executor(None, self.mem.update_patterns)
        pending = await loop.run_in_executor(None, lambda: db.sessions_needing_episode(exclude=[self.mem.current_session()]))
        log.info("episodes: %d session(s) waiting for an episode — built while ORA is idle", len(pending))
        backoff = 0.0
        while not self.stopping:
            if not getattr(config, "EPISODES_ENABLED", True) or backoff:
                await self._nap(backoff or 30.0)
                backoff = 0.0
                continue
            if self.busy() or getattr(self.llm, "pin", ""):              # A11 work mode: the 35B is loaded — wait
                await self._nap(2.0)
                continue
            sid, live = await loop.run_in_executor(None, self._next_job)
            if not sid:
                await self._nap(30.0)
                continue
            self.job_sid = sid
            self.job = loop.create_task(self.build(sid, live=live), name="ora-episode-build")
            try:
                await self.job
            except asyncio.CancelledError:
                if self.stopping:
                    raise
                self.job, self.job_sid = None, ""
                await self._nap(float(getattr(config, "EPISODE_IDLE_S", 20)))
            except EpisodeError as exc:
                self.failed[sid] = self.failed.get(sid, 0) + 1
                log.warning("episodes: %s — %s (try %d of 2 this launch)", sid, exc, self.failed[sid])
            except Exception as exc:
                if _unreachable(exc):
                    # LM Studio down / timed out: nothing will build — wait, longer each time (≤ 10 min)
                    down = min(600.0, 60.0 * (2 ** min(self.down_streak, 4)))
                    self.down_streak += 1
                    log.warning("episodes: %s unreachable building %s (%s) — retrying in %.0f s",
                                server_name(self.llm), sid, str(exc)[:120] or type(exc).__name__, down)
                    backoff = down
                else:
                    # O4 #26: anything else is about this session — it used to be retried every
                    # 60 s forever, ahead of every other session. Two strikes, then next launch.
                    self.failed[sid] = self.failed.get(sid, 0) + 1
                    log.warning("episodes: build of %s failed (%s: %s) — try %d of 2 this launch",
                                sid, type(exc).__name__, str(exc)[:160], self.failed[sid])
            else:
                self.down_streak = 0
            finally:
                self.job, self.job_sid = None, ""

    async def _nap(self, s: float) -> None:
        self.kick.clear()
        try:
            await asyncio.wait_for(self.kick.wait(), timeout=s)
        except asyncio.TimeoutError:
            pass

    def _next_job(self):
        db = self.mem.archive_db()
        if db is None:
            return "", False
        cur = self.mem.current_session()
        for row in db.sessions_needing_episode(exclude=[cur], limit=50):
            if self.failed.get(row["id"], 0) < 2:
                return row["id"], False
        info = db.session_info(cur)
        n = int((info or {}).get("turns") or 0)
        min_turns = int(getattr(config, "EPISODE_MIN_TURNS", 3))
        if (n >= min_turns and n > self.last_live_built and self.failed.get(cur, 0) < 2
                and self.idle_for() >= float(getattr(config, "EPISODE_LIVE_IDLE_S", 900))):
            return cur, True
        return "", False

    async def build(self, sid: str, *, live: bool = False) -> Optional[int]:
        loop = asyncio.get_running_loop()
        db = self.mem.archive_db()
        turns = await loop.run_in_executor(None, db.session_turns, sid)
        if not turns:
            return None
        t0 = time.perf_counter()
        info = await loop.run_in_executor(None, db.session_info, sid) or {}
        date = (info.get("started") or turns[0].get("ts") or "")[:10]
        min_turns = int(getattr(config, "EPISODE_MIN_TURNS", 3))
        if len(turns) < min_turns:
            data, model = plain_episode(turns), "none"
        else:
            data = await summarize(self.llm, turns)
            model = self.llm.model() or "local"
        title = re.sub(r"\s+", " ", str(data.get("title") or "")).strip()[:120] or "Conversation"
        summary = re.sub(r"\s+", " ", str(data.get("summary") or "")).strip()[:1200]
        topics, decisions, threads = _items(data.get("topics"), 6), _items(data.get("decisions")), _items(data.get("open_threads"))
        cands = learned(data, turns) if model != "none" else []
        eid = await loop.run_in_executor(None, lambda: db.upsert_episode(
            sid, date=date, title=title, summary=summary, topics="\n".join(topics), decisions="\n".join(decisions),
            open_threads="\n".join(threads), model=model))
        if eid is not None and eid < 0:
            # O4 #10: Grant deleted this chat while it was being summarised — drop the episode
            # and its learned lines with it
            log.info("episode: %s was forgotten during the build — dropped (nothing learned)", sid)
            self.failed[sid] = 2
            return None
        added = 0
        if cands and getattr(config, "PROFILE_LEARN", True):
            added = await loop.run_in_executor(None, self.mem.learn_lines, cands, f"chat {date}")
        if live:
            self.last_live_built = len(turns)
            await loop.run_in_executor(None, self.mem.update_patterns)
        self.mem.episodes_changed()
        self.built += 1
        log.info("episode: %s %s — %r · %d topic(s) · %d open · %d learned line(s) (%d kept) · %s · %.0f ms",
                 sid, "(live)" if live else "", title, len(topics), len(threads), len(cands), added, model,
                 (time.perf_counter() - t0) * 1000)
        return eid


_worker: Optional[EpisodeWorker] = None


def start(llm, memory_mod, loop, *, turn_active, idle_for) -> EpisodeWorker:
    global _worker
    _worker = EpisodeWorker(llm, memory_mod, turn_active=turn_active, idle_for=idle_for)
    _worker.start(loop)
    return _worker


async def stop() -> None:
    global _worker
    w, _worker = _worker, None
    if w:
        await w.stop()


def status() -> Optional[dict]:
    w = _worker
    if w is None:
        return None
    try:
        return w.status()
    except Exception:
        return None


def yield_now(why: str = "speech") -> None:
    """Called from the session on speech start / turn start. Never raises."""
    w = _worker
    if w is not None:
        try:
            w.yield_now(why)
        except Exception:
            pass
