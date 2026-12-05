"""
A10.3 — per-turn recall. Before the local brain answers, Grant's words are
searched against everything ORA remembers and the best few pieces ride along
with his latest message (never saved to the history, never sent to Claude):

    gate ─► keyword (FTS5/BM25) + meaning (bge-small vectors) over
            exchanges · episodes · non-core profile lines
         ─► reciprocal-rank fusion ─► recency boost ─► score floor
         ─► ≤ 3 dated, verbatim snippets (+ ≤ 2 profile lines), ≤ ~300 tokens

Date phrases ("yesterday", "last week", "on Tuesday", "October 3rd") narrow
the search to that range and bring in the episodes from it. A memory
question that finds nothing gets an explicit "nothing in memory" note, so the
model says it doesn't remember instead of inventing.

Pure functions + small classes: no event loop, no config writes. session.py
runs recall() in a thread with a hard timeout (config.RECALL_TIMEOUT_MS) — a
slow or failed recall means the turn goes on without it.
"""
from __future__ import annotations

import datetime as _dt
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import config
from .memdb import fts_query

log = logging.getLogger("ora.recall")


def _c(name: str, default):
    return getattr(config, name, default)


# =================================================================== gate ====
_FILLER = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|yeah|yep|yup|yes|no|nope|nah|sure|thanks?|thank you|cool|nice|great|awesome|alright|"
    r"all right|got it|right|hmm+|uh+|um+|wow|lol|haha|good|fine|perfect|stop|wait|go on|never ?mind|"
    r"good (?:morning|night|evening|afternoon)|hey|hi|hello|ora|aura|bye|see you)[\s,.!?]*)+$", re.I)

_MEMQ = re.compile(
    r"\b(?:what (?:did|have|were) (?:we|i|you) (?:been )?(?:talk(?:ed|ing)?|chat(?:ted)?|discuss(?:ed)?|say|said|"
    r"tell|told|decide(?:d)?|mention(?:ed)?|go over|went over|cover(?:ed)?)|"
    r"do you (?:still )?remember|you remember|remember when|remember (?:what|that|how|the)|"
    r"did i (?:ever )?(?:tell|mention|say|ask)|have i (?:ever )?(?:told|mentioned|said|asked)|"
    r"(?:last|that) time (?:we|i|you)|when did (?:we|i) (?:talk|discuss|mention|say)|"
    r"remind me (?:what|when|about|of)|we (?:talked|spoke|discussed|chatted) about|"
    r"what was (?:that|the) .{0,40}(?:we|i) (?:talked|mentioned|said)|"
    r"what do you know about (?:my|the)|"
    r"(?:our|the) (?:last|earlier|previous|other) (?:conversation|chat|talk))", re.I)

# words that say "search your memory", not what to search for
_MEMQ_WORDS = set("""remember remembered talk talked talking discuss discussed chat chatted conversation conversations
mention mentioned told tell say said spoke speak decide decided recall remind last time earlier previous ago
week weeks month months day days year yesterday today tonight morning afternoon evening night weekend recently lately
other monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december jan feb mar apr jun jul aug sep sept oct nov dec ever before went cover covered""".split())


def is_memory_question(text: str) -> bool:
    """'What did we talk about …', 'do you remember …', 'did I tell you …' —
    answered from memory: never routed to Claude or the live-news path."""
    return bool(_MEMQ.search(text or ""))


def gate(text: str, has_dates: bool, memq: bool) -> str:
    """'' = search; otherwise the reason it was skipped."""
    t = (text or "").strip()
    if not t:
        return "empty"
    if memq or has_dates:
        return ""
    if _FILLER.match(t):
        return "filler"
    if len(re.findall(r"[A-Za-z0-9']+", t)) < int(_c("RECALL_MIN_WORDS", 4)):
        return "short"
    return ""


_MONTHS_RX = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
              r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATE_SPAN = re.compile(
    r"\b(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|a couple(?: of)?|couple of|a few|a) "
    r"(?:days?|weeks?|months?) ago\b|\b(?:the )?\d{1,2}(?:st|nd|rd|th)? of " + _MONTHS_RX + r"\b|\b"
    + _MONTHS_RX + r"\.? \d{1,2}(?:st|nd|rd|th)?\b|\b\d{1,2}/\d{1,2}\b", re.I)


def keyword_text(text: str) -> str:
    """Grant's words minus the memory-question phrasing and date words, for BM25."""
    words = re.findall(r"[A-Za-z0-9']+", _DATE_SPAN.sub(" ", (text or "")).lower())
    return " ".join(w for w in words if w not in _MEMQ_WORDS)


# ================================================================== dates ====
_WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july",
                                            "august", "september", "october", "november", "december"])}
_MONTHS.update({"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
                "oct": 10, "nov": 11, "dec": 12})
_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "a couple of": 2, "a couple": 2, "couple of": 2, "a few": 3, "few": 3, "a": 1}


@dataclass
class DateRange:
    start: _dt.date
    end: _dt.date
    label: str

    def iso(self) -> Tuple[str, str]:
        return self.start.isoformat(), self.end.isoformat() + "T23:59:59"


def _num(s: str) -> Optional[int]:
    s = s.strip().lower()
    return int(s) if s.isdigit() else _NUMW.get(s)


def parse_dates(text: str, today: Optional[_dt.date] = None) -> Optional[DateRange]:
    """The first date phrase in `text` → an inclusive day range, or None."""
    t = (text or "").lower()
    d = today or _dt.date.today()
    one = lambda x, label: DateRange(x, x, label)                       # noqa: E731
    m = re.search(r"\b(?:the )?day before yesterday\b", t)
    if m:
        return one(d - _dt.timedelta(days=2), "the day before yesterday")
    if re.search(r"\b(?:yesterday|last night)\b", t):
        return one(d - _dt.timedelta(days=1), "yesterday")
    if re.search(r"\b(?:earlier today|this morning|this afternoon|today|tonight|this evening)\b", t):
        return one(d, "today")
    m = re.search(r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|a couple(?: of)?|couple of|a few|a)"
                  r" (day|days|week|weeks|month|months) ago\b", t)
    if m:
        n = _num(m.group(1)) or 1
        unit = m.group(2)
        if unit.startswith("day"):
            x = d - _dt.timedelta(days=n)
            lo = x - _dt.timedelta(days=1 if "few" in m.group(1) or "couple" in m.group(1) else 0)
            return DateRange(lo, min(d, x + _dt.timedelta(days=1 if "few" in m.group(1) else 0)), m.group(0))
        span = 7 if unit.startswith("week") else 30
        x = d - _dt.timedelta(days=n * span)
        return DateRange(x - _dt.timedelta(days=span // 2), min(d, x + _dt.timedelta(days=span // 2)), m.group(0))
    if re.search(r"\b(?:the other day|a few days back|couple (?:of )?days back)\b", t):
        return DateRange(d - _dt.timedelta(days=6), d - _dt.timedelta(days=1), "the other day")
    if re.search(r"\b(?:recently|lately|these days)\b", t):
        return DateRange(d - _dt.timedelta(days=14), d, "recently")
    monday = d - _dt.timedelta(days=d.weekday())
    if re.search(r"\blast week(?:end)?\b", t):
        if "weekend" in t:
            sat = monday - _dt.timedelta(days=2)
            return DateRange(sat, sat + _dt.timedelta(days=1), "last weekend")
        return DateRange(monday - _dt.timedelta(days=7), max(monday - _dt.timedelta(days=1), d - _dt.timedelta(days=1)),
                         "last week")
    if re.search(r"\bthis week\b", t):
        return DateRange(monday, d, "this week")
    if re.search(r"\bthis weekend\b", t):
        sat = monday + _dt.timedelta(days=5)
        return DateRange(sat if sat <= d else sat - _dt.timedelta(days=7),
                         min(d, (sat if sat <= d else sat - _dt.timedelta(days=7)) + _dt.timedelta(days=1)), "this weekend")
    if re.search(r"\blast month\b", t):
        first = d.replace(day=1)
        prev = (first - _dt.timedelta(days=1)).replace(day=1)
        return DateRange(prev, d - _dt.timedelta(days=1), "last month")
    if re.search(r"\bthis month\b", t):
        return DateRange(d.replace(day=1), d, "this month")
    m = re.search(r"\b(last |this |on |that )?(" + "|".join(_WD) + r")\b", t)
    if m:
        wd = _WD.index(m.group(2))
        back = (d.weekday() - wd) % 7
        if back == 0 and (m.group(1) or "").strip() != "this":
            back = 7
        x = d - _dt.timedelta(days=back)
        return one(x, m.group(2).capitalize())
    m = re.search(r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.? (\d{1,2})(?:st|nd|rd|th)?\b", t) \
        or re.search(r"\b(?:the )?(\d{1,2})(?:st|nd|rd|th)? of (" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\b", t)
    if m:
        a, b = m.group(1), m.group(2)
        mon, day = (_MONTHS[a], int(b)) if a in _MONTHS else (_MONTHS[b], int(a))
        try:
            x = _dt.date(d.year, mon, day)
        except ValueError:
            return None
        if x > d:
            x = x.replace(year=d.year - 1)
        return one(x, x.strftime("%B %d").replace(" 0", " "))
    m = re.search(r"\b(\d{1,2})/(\d{1,2})\b", t)
    if m:
        try:
            x = _dt.date(d.year, int(m.group(1)), int(m.group(2)))
        except ValueError:
            return None
        if x > d:
            x = x.replace(year=d.year - 1)
        return one(x, x.isoformat())
    return None


def when(date: str, today: Optional[_dt.date] = None) -> str:
    """'2026-10-08' → 'Thu Oct 8 (yesterday)'."""
    try:
        x = _dt.date.fromisoformat((date or "")[:10])
    except ValueError:
        return date or "an earlier day"
    d = today or _dt.date.today()
    n = (d - x).days
    rel = ("today" if n == 0 else "yesterday" if n == 1 else f"{n} days ago" if n < 14
           else f"{round(n / 7)} weeks ago" if n < 60 else f"{round(n / 30)} months ago")
    return f"{x.strftime('%a %b')} {x.day} ({rel})"


# ========================================================== profile index ====
_PWORD = re.compile(r"[A-Za-z0-9']+")
_PSTOP = set("""a an the and or but if of to in on at by for with from as is are was were be been it its i i'm my me you
your he his him she her they them we our this that these those do does did have has had not no so very really just
what which who whom how when where why about into than then there here also like likes""".split())


def _pwords(text: str) -> set:
    out = set()
    for w in _PWORD.findall((text or "").lower()):
        if w in _PSTOP or len(w) < 3:
            continue
        out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    return out


class ProfileIndex:
    """The non-core profile lines (Work, Hobbies, Tastes …) with their vectors.
    update() is cheap when nothing changed; the vector worker calls it with the
    embedder, the turn path without (lexical only until the worker catches up)."""

    def __init__(self):
        self._lock = threading.Lock()
        self.items: List[Tuple[str, str, str]] = []      # (section, text, date)
        self.words: List[set] = []
        self.mat: Optional[np.ndarray] = None
        self.key: Optional[tuple] = None

    def update(self, items: Sequence[Tuple[str, str, str]], embedder=None) -> bool:
        key = tuple(items)
        with self._lock:
            same = key == self.key
            have_vec = self.mat is not None
        if same and (have_vec or embedder is None):
            return False
        mat = None
        if embedder is not None and items:
            mat = embedder.encode([f"{s}: {t}" for s, t, _ in items])
        with self._lock:
            self.items, self.key = list(items), key
            self.words = [_pwords(t) for _, t, _ in items]
            self.mat = mat if mat is not None and len(mat) == len(items) else None
        return True

    @property
    def embedded(self) -> bool:
        return self.mat is not None or not self.items

    def search(self, qv: Optional[np.ndarray], text: str, k: int = 10):
        """→ (by meaning [(i, cos)], by words [(i, overlap)], cos for every item, the items searched)."""
        with self._lock:
            items, words, mat = self.items, self.words, self.mat
        if not items:
            return [], [], {}, []
        cos: Dict[int, float] = {}
        vec: List[Tuple[int, float]] = []
        if qv is not None and mat is not None and mat.shape[1] == qv.shape[-1]:
            s = mat @ qv
            cos = {i: float(v) for i, v in enumerate(s)}
            vec = sorted(cos.items(), key=lambda x: -x[1])[:k]
        qw = _pwords(text)
        lex = sorted(((i, float(len(qw & w))) for i, w in enumerate(words) if qw & w), key=lambda x: -x[1])[:k]
        return vec, lex, cos, items


# ================================================================ search ====
@dataclass
class Hit:
    kind: str                      # turn | episode | profile
    ref: object                    # turn id · episode id · profile index
    date: str = ""                 # YYYY-MM-DD
    session: str = ""
    score: float = 0.0
    cos: Optional[float] = None
    bm25_rank: Optional[int] = None
    lex: float = 0.0
    in_range: bool = False
    line: str = ""
    topic: str = ""                # callback key: the session it came from

    def age_days(self, today: _dt.date) -> int:
        try:
            return (today - _dt.date.fromisoformat(self.date[:10])).days
        except ValueError:
            return 0


@dataclass
class Result:
    block: str = ""
    hits: List[Hit] = field(default_factory=list)
    ms: float = 0.0
    skipped: str = ""
    top: Optional[float] = None
    memq: bool = False
    dates: Optional[DateRange] = None
    callback: Optional[Hit] = None
    note: str = ""                 # "nothing found" / "nothing in range" (still a block)

    def summary(self) -> str:
        if self.skipped:
            return f"recall: skipped ({self.skipped}) · {self.ms:.0f} ms"
        kinds: Dict[str, int] = {}
        for h in self.hits:
            kinds[h.kind] = kinds.get(h.kind, 0) + 1
        what = ", ".join(f"{n} {k}" for k, n in kinds.items()) or "none"
        top = "-" if self.top is None else f"{self.top:.2f}"
        extra = []
        if self.dates:
            extra.append(f"dates {self.dates.label} {self.dates.start}..{self.dates.end}")
        if self.memq:
            extra.append("memory question")
        if self.callback:
            extra.append(f"callback {self.callback.date}")
        if self.note:
            extra.append(self.note)
        return (f"recall: {self.ms:.0f} ms · {len(self.hits)} hit(s) ({what}) · top {top}"
                + ("" if not extra else " · " + " · ".join(extra)))


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _clip(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0].rstrip(",.;:-")
    return cut + "…"


def _cos_for(index, qv: np.ndarray, ids: Iterable[int]) -> Dict[int, float]:
    """Cosine of the query against specific stored ids (BM25 hits, a date range)."""
    ids = list(ids)
    if index is None or qv is None or not ids:
        return {}
    iids, mat = index.snapshot() if hasattr(index, "snapshot") else (index.ids, index.mat)   # O4 #11: one consistent pair
    if not len(iids) or mat.shape[1] != qv.shape[-1]:
        return {}
    want = np.asarray(ids, dtype=np.int64)
    mask = np.isin(iids, want)
    if not mask.any():
        return {}
    s = mat[mask] @ qv
    return {int(i): float(v) for i, v in zip(iids[mask], s)}


def _rrf(lists: Sequence[Sequence[object]], k: int = 60) -> Dict[object, float]:
    out: Dict[object, float] = {}
    for lst in lists:
        for r, key in enumerate(lst):
            out[key] = out.get(key, 0.0) + 1.0 / (k + r + 1)
    return out


def _turn_line(row: dict, db, today: _dt.date) -> str:
    w = when(row.get("ts", ""), today)
    if row.get("source") == "interview":
        q = None
        try:
            prev = db.prev_turn(row["id"])
            q = prev and prev.get("assistant")
        except Exception:
            q = None
        asked = f'you asked "{_clip(q, 120)}" — ' if q else ""
        return f'- {w}, first-run interview: {asked}Grant answered "{_clip(row.get("user", ""), 220)}"'
    return (f'- {w}: Grant said "{_clip(row.get("user", ""), 200)}" — '
            f'you replied "{_clip(row.get("assistant", ""), 160)}"')


def _episode_line(e: dict, today: _dt.date) -> str:
    line = f'- {when(e.get("date", ""), today)}, conversation "{_clip(e.get("title", ""), 60)}": {_clip(e.get("summary", ""), 260)}'
    if e.get("decisions"):
        line += " Decided: " + _clip("; ".join(e["decisions"].splitlines()), 120) + "."
    if e.get("open_threads"):
        line += " Still open: " + _clip("; ".join(e["open_threads"].splitlines()), 120) + "."
    return line


def recall(text: str, *, db, embedder=None, turn_index=None, ep_index=None, profile_index: Optional[ProfileIndex] = None,
           exclude_session: str = "", exclude_texts: Iterable[str] = (), state: Optional[dict] = None,
           turn_no: int = 0, today: Optional[_dt.date] = None) -> Result:
    """One turn's recall. Never raises for ordinary failures (keyword-only when
    the embedder is missing; empty Result when the db is)."""
    t0 = time.perf_counter()
    today = today or _dt.date.today()
    memq = is_memory_question(text)
    dr = parse_dates(text, today)
    res = Result(memq=memq, dates=dr)
    why = gate(text, dr is not None, memq)
    if why or db is None:
        res.skipped = why or "no archive"
        res.ms = (time.perf_counter() - t0) * 1000
        return res

    qv = None
    if embedder is not None and getattr(embedder, "ready", False):
        try:
            qv = embedder.encode_one(text, query=True)
        except Exception as exc:
            log.warning("recall: query embedding failed (%s) — keyword search only", exc)
    kw = keyword_text(text)
    has_kw = bool(fts_query(kw))
    excl = {_norm(x) for x in exclude_texts if x}
    min_cos = float(_c("RECALL_MIN_COS", 0.72))
    kw_cos = float(_c("RECALL_KEYWORD_COS", 0.62))
    pool = int(_c("RECALL_POOL", 20))

    # ---------------------------------------------------------------- turns
    range_ids: Optional[set] = None
    if dr:
        a, b = dr.iso()
        range_ids = set(db.turn_ids_between(a, b, exclude_session))
    bm = db.search_turns(kw, pool * 2) if has_kw else []
    if range_ids is not None:
        bm = [(i, s) for i, s in bm if i in range_ids]
    bm_ids = [i for i, _ in bm[:pool]]
    if qv is not None and turn_index is not None:
        if range_ids is not None:
            c = _cos_for(turn_index, qv, range_ids)
            vec = sorted(c.items(), key=lambda x: -x[1])[:pool]
        else:
            vec = turn_index.search(qv, pool * 2)
    else:
        vec = []
    vec_ids = [i for i, _ in vec]
    cos_t = dict(vec)
    cos_t.update(_cos_for(turn_index, qv, [i for i in bm_ids if i not in cos_t]))
    fused = _rrf([bm_ids, vec_ids])
    rows = {r["id"]: r for r in db.get_turns(list(fused))} if fused else {}

    qwords = _pwords(kw)
    for tid in list(fused):                              # interview rows hold the NEXT question → maybe remap
        r = rows.get(tid)
        if not r or r.get("source") != "interview" or not qwords:
            continue
        try:
            prev = db.prev_turn(tid)
            this = _pwords(((prev or {}).get("assistant") or "") + " " + r.get("user", ""))
            if len(qwords & _pwords(r.get("assistant", ""))) > len(qwords & this):
                nxt = db.next_turn(tid)
                if nxt and nxt.get("source") == "interview":
                    sc = fused.pop(tid)
                    fused[nxt["id"]] = max(fused.get(nxt["id"], 0.0), sc)
                    rows[nxt["id"]] = nxt
                    if nxt["id"] not in cos_t:
                        cos_t.update(_cos_for(turn_index, qv, [nxt["id"]]))
                    if tid in bm_ids:
                        bm_ids[bm_ids.index(tid)] = nxt["id"]
        except Exception:
            log.debug("recall: interview remap failed for %s", tid, exc_info=True)

    hits: List[Hit] = []
    for tid, sc in fused.items():
        r = rows.get(tid)
        if not r or r.get("session_id") == exclude_session or _norm(r.get("user")) in excl:
            continue
        h = Hit("turn", tid, (r.get("ts") or "")[:10], r.get("session_id", ""), sc, cos_t.get(tid),
                bm_ids.index(tid) if tid in bm_ids else None, in_range=range_ids is not None)
        h.topic = h.session
        h.line = _turn_line(r, db, today)
        hits.append(h)

    # ------------------------------------------------------------- episodes
    ep_rows: Dict[int, dict] = {}
    ebm = db.search_episodes(kw, pool) if has_kw else []
    evec = ep_index.search(qv, pool) if (qv is not None and ep_index is not None) else []
    in_range_eps: List[dict] = []
    if dr:
        in_range_eps = [e for e in db.episodes_between(dr.start.isoformat(), dr.end.isoformat())
                        if e.get("session_id") != exclude_session]
        rset = {e["id"] for e in in_range_eps}
        ebm = [(i, s) for i, s in ebm if i in rset]
        evec = [(i, s) for i, s in evec if i in rset]
        ep_rows.update({e["id"]: e for e in in_range_eps})
    ebm_ids = [i for i, _ in ebm]
    ecos = dict(evec)
    ecos.update(_cos_for(ep_index, qv, [i for i in ebm_ids if i not in ecos]))
    ecos.update(_cos_for(ep_index, qv, [e["id"] for e in in_range_eps if e["id"] not in ecos]))
    efused = _rrf([ebm_ids, [i for i, _ in evec]])
    for e in in_range_eps:                                # a date question always sees that range's episodes
        efused.setdefault(e["id"], 1.0 / 62)
    need = [i for i in efused if i not in ep_rows]
    if need:
        for e in db.episodes_by_ids(need):
            ep_rows[e["id"]] = e
    for eid, sc in efused.items():
        e = ep_rows.get(eid)
        if not e or e.get("session_id") == exclude_session:
            continue
        h = Hit("episode", eid, e.get("date", ""), e.get("session_id", ""), sc, ecos.get(eid),
                ebm_ids.index(eid) if eid in ebm_ids else None, in_range=bool(dr))
        h.topic = h.session
        h.line = _episode_line(e, today)
        hits.append(h)

    # -------------------------------------------------------------- profile
    phits: List[Hit] = []
    if profile_index is not None:
        pvec, plex, pcos, pitems = profile_index.search(qv, text, pool)
        pf = _rrf([[i for i, _ in pvec], [i for i, _ in plex]])
        lexd = dict(plex)
        for i, sc in pf.items():
            sec, line, date = pitems[i]
            phits.append(Hit("profile", i, date, "", sc, pcos.get(i), None, lex=lexd.get(i, 0.0),
                             line=f"- About Grant ({sec}): {_clip(line, 200)}"))

    # ---------------------------------------------------------------- floor
    def keep(h: Hit) -> bool:
        if h.kind == "episode" and dr and h.in_range and not has_kw:
            return True                                  # "what did we talk about yesterday"
        if h.cos is None:                                # keyword-only mode
            return h.bm25_rank is not None and h.bm25_rank < 3
        if h.cos >= min_cos:
            return True
        return h.bm25_rank is not None and h.bm25_rank < 5 and h.cos >= kw_cos

    def keep_p(h: Hit) -> bool:
        if h.cos is None:
            return h.lex >= 2
        return h.cos >= float(_c("RECALL_PROFILE_MIN_COS", 0.70)) or (h.lex >= 1 and h.cos >= kw_cos) or h.lex >= 2

    boost = float(_c("RECALL_RECENCY_BOOST", 0.25))
    for h in hits:
        h.score *= 1.0 + boost * math.exp(-max(0, h.age_days(today)) / 30.0)
        if h.cos is not None:
            h.score *= 0.5 + h.cos                       # meaning breaks RRF ties
    from . import memgate                                # A14: gated topics only when he raises them
    if not memgate.raised(text):
        hits = [h for h in hits if not memgate.touches(h.line) and not memgate.touches(
            (ep_rows.get(h.ref) or {}).get("title", "") if h.kind == "episode" else "")]
        phits = [h for h in phits if not memgate.touches(h.line)]
    unfiltered = hits
    hits = sorted((h for h in hits if keep(h)), key=lambda h: -h.score)
    phits = sorted((h for h in phits if keep_p(h)), key=lambda h: -h.score)

    chosen: List[Hit] = []
    per_session: Dict[str, int] = {}
    max_hits = int(_c("RECALL_MAX_HITS", 3))
    if dr and not has_kw:
        # range question: that range's longest conversations first (A10.5 real run: "what did we talk
        # about on October 8th" got three 1-turn sessions and missed the 155-turn one), the rest of the
        # range as one line of titles so the answer covers the whole day
        size = lambda h: int((ep_rows.get(h.ref) or {}).get("turns") or 0)  # noqa: E731
        eps = sorted((h for h in hits if h.kind == "episode"), key=lambda h: (-size(h), h.date), reverse=False)
        chosen = eps[:max_hits]
        rest = [h for h in eps[max_hits:] if size(h) > 1] or eps[max_hits:]
        if rest:
            titles = "; ".join(f'"{_clip((ep_rows.get(h.ref) or {}).get("title", ""), 50)}"' for h in rest[:8])
            more = f" and {len(rest) - 8} more" if len(rest) > 8 else ""
            chosen.append(Hit("summary", None, rest[0].date, "", 0.0, None, None, in_range=True,
                              line=_clip(f"- Also from {dr.label}: {titles}{more}.", 420)))
        if not chosen:                                   # no episode built yet — the range's own words
            chosen = sorted((h for h in unfiltered if h.kind == "turn"), key=lambda h: int(h.ref))[:max_hits]
    else:
        for h in hits:
            if len(chosen) >= max_hits:
                break
            if per_session.get(h.session, 0) >= 2:
                continue
            per_session[h.session] = per_session.get(h.session, 0) + 1
            chosen.append(h)
    chosen += phits[:int(_c("RECALL_PROFILE_HITS", 2))]

    # --------------------------------------------------------------- budget
    budget = int(_c("RECALL_MAX_CHARS", 1200))
    lines, used, final = [], 0, []
    for h in chosen:
        if used + len(h.line) > budget:
            continue
        lines.append(h.line)
        used += len(h.line) + 1
        final.append(h)
    res.hits = final
    cs = [h.cos for h in final if h.cos is not None]
    res.top = max(cs) if cs else None

    # ------------------------------------------------------------- callback
    if final and not memq and state is not None and _c("PROACTIVE_CALLBACKS", True):
        res.callback = pick_callback(final, state, turn_no, today)

    # ---------------------------------------------------------------- block
    if lines:
        head = ("[Memory: retrieved from your earlier conversations with Grant for this message. It is real, but "
                "use it only if it helps answer him; never add details that are not written here.]")
        tail = []
        if dr and not any(h.kind != "profile" for h in final):
            tail.append(f"[Nothing in memory from {dr.label}. If he asks about it, say you don't remember.]")
            res.note = "nothing in range"
        if res.callback is not None:
            w = when(res.callback.date, today)
            rel = w.split(" (", 1)[1].rstrip(")") if " (" in w else f"on {w}"
            tail.append(f"[If it fits naturally, mention in a few words that you two talked about this {rel}.]")
        res.block = head + "\n" + "\n".join(lines) + ("\n" + "\n".join(tail) if tail else "") + "\n[Grant says:]\n"
    elif memq or dr:
        span = f" from {dr.label}" if dr else ""
        res.note = "nothing found"
        res.block = (f"[Memory search: nothing{span} about this in your memory of earlier conversations. "
                     "Say you don't remember it; do not guess or make anything up.]\n[Grant says:]\n")
    res.ms = (time.perf_counter() - t0) * 1000
    return res


def pick_callback(hits: Sequence[Hit], state: dict, turn_no: int, today: _dt.date) -> Optional[Hit]:
    """Proactive mid-chat callback: a strong hit ≥ 1 day old, at most one every
    RECALL_CALLBACK_EVERY turns, once per earlier conversation per session.
    Read-only on `state`; the session commits it when the block is used."""
    every = int(_c("RECALL_CALLBACK_EVERY", 5))
    if turn_no - int(state.get("last_turn", -10 ** 6)) < every:
        return None
    done = set(state.get("topics", ()))
    strong = float(_c("RECALL_CALLBACK_COS", 0.80))
    for h in hits:
        if h.kind == "profile" or h.cos is None or h.cos < strong:
            continue
        if h.age_days(today) < 1 or (h.topic and h.topic in done):
            continue
        return h
    return None


def commit_callback(state: dict, hit: Hit, turn_no: int) -> None:
    state["last_turn"] = turn_no
    state.setdefault("topics", set()).add(hit.topic)
