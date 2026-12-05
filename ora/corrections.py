"""A16 C2 — a correction replaces the memory line it contradicts.

2026-10-13: a core profile line held the wrong birthday (a relative's date,
filed by mistake). The user corrected ORA twice in one session; the line stayed,
so ORA kept saying it. The episode builder
only ever ADDS lines (a new line similar to an old one is skipped), and the
voice "that's wrong" path only reaches lines recall brought in — never the
always-on core lines.

Here: when Grant's line reads as a correction of ORA's previous reply, the
profile lines that reply could have come from are shortlisted by shared words
(deterministic), and one small structured LLM call — run after ORA has finished
speaking — says which of them his words contradict and what the fact is
instead. Guards: only shortlisted lines, at most 2 removed, the new fact must
use his own words. Every removal is logged to the archive (profile_log) and
shown as a notice, so a wrong call is visible and undoable.
"""
from __future__ import annotations

import json
import logging
import re
from typing import List, Optional, Sequence, Tuple

from . import config, profile

log = logging.getLogger("ora.corrections")

CORRECTION = re.compile(
    r"^\s*(?:no\b(?![\s,]+(?:problem|worries|thanks|thank|need|way|idea|rush|clue)\b)|nope\b|nah\b|actually\b|"
    r"that'?s (?:not|wrong|incorrect)|wrong\b|incorrect\b|not (?:true|right|correct)\b|you'?re wrong|"
    r"you got (?:it|that) wrong|i didn'?t say|i never said|i said\b)", re.I)
MONTHS = set("january february march april may june july august september october november december".split())
_NUM = re.compile(r"\b\d{1,4}\b")
_ORD = {w: str(i) for i, w in enumerate("zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
                                         "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
                                         "nineteenth twentieth".split())}

SYSTEM = """You keep ORA's memory about its user, Grant, correct.
ORA said something and Grant corrected it. Below are numbered memory lines that ORA may have drawn on.
Return ONE JSON object: {"wrong": [numbers], "fact": "...", "section": "..."}
- wrong: the numbers of the lines that Grant's correction shows are FALSE. A line is false only if what Grant said contradicts it.
  A line about someone or something else, or one Grant's words don't touch, is NOT wrong. [] if none.
- fact: the corrected fact as a short fragment, using only what Grant said ("Born on December 27th, 1980"). "" if he stated none.
- section: one of SECTIONS ("" when fact is "").
Output only the JSON."""


def is_correction(text: str) -> bool:
    return bool(text and CORRECTION.search(text))


def tokens(text: str) -> Tuple[set, set]:
    """(strong, plain): strong = month names, numbers (incl. spoken ordinals), capitalised names; plain = content words."""
    raw = text or ""
    low = raw.lower()
    plain = {w for w in profile.words(low) if len(w) >= 4}
    strong = {w for w in plain if w in MONTHS}
    strong |= set(_NUM.findall(low))
    strong |= {_ORD[w] for w in re.findall(r"[a-z]+", low) if w in _ORD}
    strong |= {w.lower() for w in re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b", raw)} - {"grant", "ora", "the"}
    return strong, plain


def shortlist(said: str, lines: Sequence[Tuple[str, str]], limit: int = 8) -> List[Tuple[str, str]]:
    """Profile lines (section, text) that share a strong token or 2+ content words with what ORA said."""
    s_strong, s_plain = tokens(said)
    scored = []
    for sec, text in lines:
        if sec == profile.PATTERNS or not text:
            continue
        l_strong, l_plain = tokens(text)
        strong, plain = len(s_strong & l_strong), len(s_plain & l_plain)
        if strong >= 1 or plain >= 2:
            scored.append((strong * 3 + plain, sec, text))
    scored.sort(key=lambda x: -x[0])
    return [(sec, text) for _, sec, text in scored[:limit]]


def schema(n: int) -> dict:
    return {"type": "json_schema", "json_schema": {"name": "correction", "strict": True, "schema": {
        "type": "object",
        "properties": {"wrong": {"type": "array", "maxItems": 2, "items": {"type": "integer", "minimum": 1, "maximum": max(1, n)}},
                       "fact": {"type": "string"},
                       "section": {"type": "string", "enum": [""] + list(profile.LEARNABLE)}},
        "required": ["wrong", "fact", "section"]}}}


def messages(said: str, correction: str, cands: Sequence[Tuple[str, str]]) -> list:
    sys_prompt = SYSTEM.replace("SECTIONS", ", ".join(profile.LEARNABLE))
    body = (f"ORA said: {said.strip()[:400]}\nGrant: {correction.strip()[:300]}\n\nMemory lines:\n"
            + "\n".join(f"{i}. [{sec}] {text}" for i, (sec, text) in enumerate(cands, 1)))
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": body}]


def parse(raw: str, cands: Sequence[Tuple[str, str]], correction: str) -> dict:
    """Validated → {"remove": [(section, text)], "add": (section, fact) or None}."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except ValueError:
        data = {}
    remove = []
    for n in (data.get("wrong") or [])[:2]:
        try:
            i = int(n)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(cands) and cands[i - 1] not in remove:
            remove.append(cands[i - 1])
    add = None
    fact = re.sub(r"\s+", " ", str(data.get("fact") or "")).strip().rstrip(".")
    sec = profile.canon(str(data.get("section") or ""))
    if fact and len(fact) <= 160:
        from .episodes import grounded
        if grounded(fact, correction):
            add = (sec if sec in profile.LEARNABLE else profile.best_section(fact), fact)
        else:
            log.info("correction: dropped ungrounded fact %r (he said %r)", fact, correction[:80])
    return {"remove": remove, "add": add}


def apply(path, result: dict) -> dict:
    """Remove the contradicted lines (exact text), then add the corrected fact. → what changed."""
    gone, added = [], None
    for sec, text in result.get("remove") or []:
        with profile._lock:
            prof = profile.load(path)
            ls = prof.sections.get(sec, [])
            idx = next((i for i, l in enumerate(ls) if l.text == text), None)
            if idx is None:
                continue
            ls.pop(idx)
            profile.save(path, prof)
        gone.append((sec, text))
    if result.get("add"):
        sec, fact = result["add"]
        ok, where = profile.add(path, sec, fact, "you said")
        if ok:
            added = (where, fact)
    return {"removed": gone, "added": added}
