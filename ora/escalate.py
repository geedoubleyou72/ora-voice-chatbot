"""
A7 escalation — when the local 8B hands a question to Claude.

Two ways in:
  1. "Think hard …" (or "ask Claude …") at the start of an utterance → parse_think()
     → straight to Claude, no local LLM round trip.
  2. The 8B decides: the LM Studio request carries one tool, `ask_claude`.
     route() reads the stream's FIRST event: text → a normal local turn (the
     text is handed back untouched, zero added latency); a tool call — or a
     leading `[ASK_CLAUDE]` tag if the model misfires tool calling → escalate.

Context for Claude = the spoken-reply system prompt + the last
A7_CONTEXT_TURNS exchanges of THIS session + the question. Seeded history
from earlier sessions and the memory files never leave the PC.
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterable, Optional

from . import config, keystore, spend

TAG = "[ASK_CLAUDE]"
TOOL_NAME = "ask_claude"
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": ("Hand the question to a much stronger cloud model. Use it only when you are not "
                        "confident you can answer correctly: multi-step reasoning, maths, code, detailed or "
                        "specialist facts you might get wrong, and anything current you can't know — news, "
                        "sports results, prices, weather, recent events. Never for small talk, opinions, or "
                        "anything simple you can answer yourself."),
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string",
                                        "description": "The user's question rewritten so it stands on its own."}},
            "required": ["question"],
        },
    },
}
TOOL_HINT = ("You have a tool called ask_claude. Call it instead of answering whenever the user asks about "
             "current events, news, sports results, prices, markets, weather, or anything that may have happened "
             "after your training, and for hard questions you might get wrong. Never tell the user you don't know, "
             "can't access current information, or are just an AI — call ask_claude instead.")

# ---- deterministic routes (A7 E3 fix: the 8B rarely calls the tool on its own) ------------
_LIVE_RX = re.compile(
    r"\b(?:news|headlines?|latest|breaking|updates? on|what(?:'s| is) (?:going on|happening)|situation|status of|developments?|"
    r"today'?s|tonight'?s|this (?:morning|afternoon|evening|week|weekend|month|year|season)|"
    r"last (?:night|week|weekend|month|game|race|match)|yesterday|right now|currently|current (?:events?|situation|price|rate|score|standings)|"
    r"scores?|standings|who won|winner of|results? of|did .{1,40}\bwin|playoffs?|grand prix|super bowl|world series|"
    r"stocks?|share price|price of|how much (?:is|does|are) .{1,40}\b(?:cost|worth|trading)|stock market|the market today|bitcoin|crypto|interest rates?|inflation|"
    r"weather|forecast|temperature (?:outside|today|tomorrow)|rain(?:ing)? (?:today|tomorrow)|"
    r"election|polls|who(?:'s| is) (?:the )?(?:current )?(?:president|prime minister|ceo|leader|coach)|release date|came out|coming out|"
    r"recent(?:ly)?|new(?:est)? (?:version|release|model|iphone|update))\b",
    re.I)
_NOT_LIVE_RX = re.compile(r"\b(?:remember|my (?:wife|name|shop|project)|image|picture|paint|draw|you (?:feel|like|think))\b", re.I)


_MORE_RX = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|so|and|yeah|hmm|ora)[\s,]+)*(?:tell me more|more (?:on|about) (?:that|it|this)|more detail|"
    r"go on|keep going|continue|what else|and then\??|what happened next|explain (?:that|more)|"
    r"(?:can you |could you )?(?:expand|elaborate)(?: on (?:that|it))?|give me (?:more|the details))\b",
    re.I)


def is_more(text: str) -> bool:
    """'Tell me more' right after a Claude answer goes back to Claude, not the 8B."""
    return bool(_MORE_RX.match(text or ""))


def needs_live(text: str) -> bool:
    """Questions whose answer depends on the outside world right now. Cheap and deterministic."""
    t = text or ""
    return bool(_LIVE_RX.search(t)) and not _NOT_LIVE_RX.search(t)


_DEFLECT_RX = re.compile(
    r"(?:\bno idea\b|\bi'?m (?:just|only) an? (?:ai|language model|assistant)\b|"
    r"\b(?:don'?t|do not|can'?t|cannot) (?:have )?(?:access(?: to)?|browse|check|look (?:it|that|things) up|search)\b.{0,40}"
    r"(?:real[- ]time|current|live|latest|recent|news|internet|web|up[- ]to[- ]date)|"
    r"\b(?:real[- ]time|current|live|up[- ]to[- ]date) (?:information|data|news|results|events)\b|"
    r"\b(?:knowledge|training) (?:cutoff|cut-off|data)\b|\bas of my (?:last )?(?:update|training|knowledge)\b|"
    r"\bnot a (?:financial |news )?(?:news )?source\b|"
    r"\b(?:after|since|past|beyond) my (?:training|knowledge|last update|cutoff)\b|"
    r"\bask[ _-]?claude\b|\b(?:call|ask|check with|hand (?:this|it|that) to) claude\b)",
    re.I)


def is_deflection(clause: str) -> bool:
    """The 8B saying it can't know — worth handing to Claude instead of speaking it."""
    return bool(_DEFLECT_RX.search(clause or ""))


TAG_HINT = ("If a question is too hard for you to answer reliably, reply with only "
            f"{TAG} followed by the question, and nothing else.")

FILLERS = (
    "Let me think about that.",
    "Good question. Give me a second.",
    "Let me think that one through.",
    "Hmm, let me work that out.",
)
_filler_cycle = itertools.cycle(range(len(FILLERS)))

SEARCH_LINE = "Looking that up."
FALLBACK_TAIL = "Here's my best answer."
LOST_LINE = "Sorry, I lost Claude partway through that."

CLAUDE_SYSTEM_TAIL = (
    "You are answering through ORA, a local voice assistant that handed this question to you; "
    "ORA has already told the user she is thinking. Your words are spoken aloud by a text-to-speech "
    "voice: answer in two or three short conversational sentences — about sixty words at most, key facts "
    "first. The user will ask if they want more; only then go longer. No markdown, lists, headings, code blocks, URLs or emoji; write numbers and "
    "symbols the way they are said. Don't mention the hand-off or that you are a different model."
)
NO_SEARCH_RULE = ("If the answer depends on live or recent information you don't have (news, scores, results, "
                  "prices, weather), say so in one sentence — never guess at dates, schedules or outcomes.")
SEARCH_RULE = ("You can search the web. Search whenever the answer depends on current or recent information "
               "(news, sports results, prices, weather, schedules) instead of guessing. Don't announce the search, "
               "and never read out URLs, site names or citations — just give the answer.")


def search_enabled() -> bool:
    return bool(config.A7_ENABLED and config.A7_WEB_SEARCH and int(config.A7_SEARCH_MAX_USES) > 0)


def search_tool() -> dict:
    """Anthropic's server-side web search (runs on their side; billed per search)."""
    t = {"type": config.A7_SEARCH_TOOL, "name": "web_search", "max_uses": max(1, int(config.A7_SEARCH_MAX_USES))}
    loc = {k: v for k, v in (("city", config.A7_LOC_CITY), ("region", config.A7_LOC_REGION),
                             ("country", config.A7_LOC_COUNTRY), ("timezone", config.A7_LOC_TZ)) if v}
    if loc:
        t["user_location"] = {"type": "approximate", **loc}
    return t


def claude_tools() -> Optional[list]:
    return [search_tool()] if search_enabled() else None

# ---- 1. "Think hard …" ---------------------------------------------------------
_THINK_RX = re.compile(
    r"^\s*(?:(?:hey|ok|okay|so|um|uh)[\s,]+)?(?:ora[\s,.!:]+)?"
    r"(?:(?:please|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to|i\s+need\s+you\s+to)\s+)?"
    r"(?P<verb>think\s+(?:really\s+|very\s+|extra\s+|super\s+)?hard(?:er)?|ask\s+(?:claude|cloud|clawed|clod|claud)\b)"
    r"[\s,.:;!?\-—]*(?:(?:and\s+then|and|then)\b[\s,]*)?(?:(?:about|on|for|with)\b[\s,]*)?(?P<rest>.*)$",
    re.I | re.S)
_PRONOUN_ONLY = re.compile(r"^(?:it|that|this|that one|this one|the last one|the last question|my last question)?$", re.I)


def parse_think(text: str) -> Optional[str]:
    """None = not a forced hand-off. '' = forced, but the question is the previous one
    ("think hard about that"). Otherwise the question with the phrase stripped."""
    m = _THINK_RX.match(text or "")
    if not m:
        return None
    rest = m.group("rest").strip().strip(" ,.;:!-—")
    if _PRONOUN_ONLY.match(rest):
        return ""
    return rest[0].upper() + rest[1:] if rest else rest


# ---- gates ------------------------------------------------------------------------
def key_saved() -> bool:
    return keystore.has_api_key()         # O4 #22: cached — no Credential Manager read per turn


def offer_tool() -> bool:
    """Send the tool to the 8B only when a hand-off could actually happen."""
    return bool(config.A7_ENABLED) and key_saved() and spend.ledger().check(0.0).ok


def gate(question_chars: int = 600) -> Optional[str]:
    """Cheap pre-check before the filler plays. Returns a ClaudeError kind, or None."""
    if not config.A7_ENABLED:
        return "disabled"
    if not key_saved():
        return "no_key"
    est = spend.worst_case(config.A7_MODEL, question_chars + 4000, int(config.A7_MAX_TOKENS),
                           int(config.A7_SEARCH_MAX_USES) if search_enabled() else 0)
    if not spend.ledger().check(est).ok:
        return "cap"
    return None


def next_filler() -> str:
    return FILLERS[next(_filler_cycle)]


def now_line(ts: Optional[float] = None) -> str:
    """Claude has no clock: give it ORA's local date and time (computer's time zone)."""
    import time as _t
    lt = _t.localtime(ts)
    hour = lt.tm_hour % 12 or 12
    return (f"Right now it is {_t.strftime('%A, %B', lt)} {lt.tm_mday}, {lt.tm_year}, "
            f"{hour}:{lt.tm_min:02d} {'AM' if lt.tm_hour < 12 else 'PM'} {_t.strftime('%Z', lt)} (the user's local time).")


def claude_system(ts: Optional[float] = None, search: Optional[bool] = None) -> str:
    base = (config.SYSTEM_PROMPT or "").strip()
    search = search_enabled() if search is None else search
    tail = CLAUDE_SYSTEM_TAIL + " " + (SEARCH_RULE if search else NO_SEARCH_RULE) + "\n\n" + now_line(ts)
    return (base + "\n\n" + tail) if base else tail


# ---- 2. routing the 8B's first event ------------------------------------------------
@dataclass
class Route:
    kind: str                         # "local" | "escalate" | "empty"
    first: str = ""                   # local: text already read; escalate(tag): text after the tag
    events: Optional[AsyncIterator] = None
    via: str = ""                     # "tool" | "tag"
    question: Optional[str] = None    # set when the tool args already arrived
    parts: list = field(default_factory=list)


_JSON_CALL = re.compile(r'"(?:name|function)"\s*:\s*"' + TOOL_NAME + '"')
_PY_TAG = "<|python_tag|>"


def _tag_state(s: str) -> str:
    """'tag' | 'json' | 'maybe' | 'no' for the stripped head of the stream.
    'json' = Llama printed the tool call as text instead of a real tool call."""
    head = s.lstrip()
    if not head:
        return "maybe"
    if head.startswith(_PY_TAG):
        head = head[len(_PY_TAG):].lstrip()
        if not head:
            return "maybe"
    if head.startswith("{"):
        if _JSON_CALL.search(head):
            return "json"
        return "maybe" if len(head) < 48 and "}" not in head else "no"
    if _PY_TAG.startswith(head[:len(_PY_TAG)]) and len(head) < len(_PY_TAG):
        return "maybe"
    up = head[:len(TAG)].upper()
    if up == TAG:
        return "tag"
    if TAG.startswith(up):
        return "maybe"
    return "no"


async def route(events: AsyncIterator) -> Route:
    """Consume as little of the stream as needed to decide. `events` yields
    ("text", s) | ("tool_start", name) | ("tool", name, args_json)."""
    buf = ""
    async for ev in events:
        kind = ev[0]
        if kind in ("tool_start", "tool"):
            if ev[1] != TOOL_NAME:
                continue
            r = Route("escalate", events=events, via="tool")
            if kind == "tool":
                r.question = question_from_args(ev[2])
            return r
        if kind != "text":
            continue
        buf += ev[1]
        st = _tag_state(buf)
        if st == "maybe":
            continue
        if st == "tag":
            head = buf.lstrip()
            return Route("escalate", first=head[len(TAG):], events=events, via="tag")
        if st == "json":
            return Route("escalate", first=buf, events=events, via="json")
        return Route("local", first=buf, events=events)
    st = _tag_state(buf)
    if st == "tag":
        return Route("escalate", first=buf.lstrip()[len(TAG):], events=None, via="tag")
    if st == "json":
        return Route("escalate", first=buf, events=None, via="json")
    return Route("local" if buf.strip() else "empty", first=buf, events=None)


def question_from_args(args: str) -> str:
    try:
        obj = json.loads(args or "{}")
        q = obj.get("question") if isinstance(obj, dict) else None
        return str(q).strip() if q else ""
    except Exception:
        m = re.search(r'"question"\s*:\s*"((?:[^"\\]|\\.)*)', args or "")
        return m.group(1).strip() if m else ""


async def collect_question(r: Route, fallback: str) -> str:
    """Drain the rest of an escalating stream (short — a question) into the question."""
    q = r.question
    text = r.first
    if r.events is not None and q is None:
        async for ev in r.events:
            if ev[0] == "tool" and ev[1] == TOOL_NAME:
                q = question_from_args(ev[2])
            elif ev[0] == "text" and r.via in ("tag", "json"):
                text += ev[1]
    if r.via == "tag" and not q:
        q = text.strip()
    if r.via == "json" and not q:
        m = re.search(r'"question"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if m:
            try:
                q = json.loads('"' + m.group(1) + '"')
            except Exception:
                q = m.group(1)
    q = (q or "").strip()
    return q if len(q.strip(" .?!")) >= 3 else (fallback or "").strip()


def strip_tag(text: str) -> str:
    head = text.lstrip()
    return head[len(TAG):].lstrip() if head[:len(TAG)].upper() == TAG else text


# ---- 3. what Claude sees ---------------------------------------------------------------
def build_context(history: Iterable[dict], question: str, turns: Optional[int] = None,
                  exclude: Optional[set] = None, image: Optional[dict] = None) -> list[dict]:
    """Last N exchanges of this session (seeded rows excluded by identity) + the question.
    The current user row (last in history) is replaced by the question. A12: `image`
    (an Anthropic image block) rides on the question only — never on the history."""
    n = int(config.A7_CONTEXT_TURNS if turns is None else turns)
    rows = [m for m in history if not (exclude and id(m) in exclude) and m.get("role") in ("user", "assistant")]
    if rows and rows[-1].get("role") == "user":
        rows = rows[:-1]
    while rows and rows[-1].get("role") == "user":      # an interrupted turn left a question with no answer
        rows = rows[:-1]
    ctx = rows[-(2 * n):] if n > 0 else []
    q = [image, {"type": "text", "text": question}] if image else question
    return [{"role": m["role"], "content": m.get("content") or ""} for m in ctx] + [
        {"role": "user", "content": q}]
