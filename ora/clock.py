"""A16 C1 — the live brain's clock.

The local model had no date or time anywhere in its prompt, so it refused the
time ("I ain't got no clock on me") and did date maths from nothing ("happy
early birthday later this month" for December 27th on October 13th).

`note()` is a short line that rides at the end of the outgoing user message only
(like the recall note) — never in the system prompt or the stored history, so
LM Studio's prompt cache still hits:

  [Right now: Tuesday, October 13, 2026, 7:31 PM. Dates in your memory —
   December 2 (in 50 days): Oldest child Jordan turns 10 on December 2nd · …]

Day counts are worked out here, not by the model. A memory line with a year
and "born"/"birthday" also gets the age that day ("he turns 54").
"""
from __future__ import annotations

import datetime as dt
import re
from typing import Iterable, List, Optional, Tuple

from . import config

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
_ABBR = {m[:3]: i + 1 for i, m in enumerate(MONTHS)} | {"sept": 9}
_MD = re.compile(r"\b(" + "|".join(MONTHS) + r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_YEAR = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")
_BORN = re.compile(r"\b(?:born|birthday|b-day|bday)\b", re.I)


def _month(word: str) -> int:
    w = word.lower().rstrip(".")
    if w in MONTHS:
        return MONTHS.index(w) + 1
    return _ABBR.get(w[:4] if w.startswith("sept") else w[:3], 0)


def now_text(now: dt.datetime) -> str:
    hour = now.strftime("%I").lstrip("0") or "12"
    return f"{now.strftime('%A')}, {now.strftime('%B')} {now.day}, {now.year}, {hour}:{now.strftime('%M %p')}"


def next_date(month: int, day: int, today: dt.date) -> Optional[dt.date]:
    for y in (today.year, today.year + 1, today.year + 2):          # Feb 29 → next leap year
        try:
            d = dt.date(y, month, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def dated_lines(lines: Iterable[str], today: dt.date, limit: int = 6) -> List[Tuple[int, str]]:
    """(days away, text) for every memory line naming a month + day, nearest first."""
    out, seen = [], set()
    for raw in lines:
        text = re.sub(r"\s+", " ", (raw or "").strip().lstrip("-").strip())
        m = _MD.search(text)
        if not m:
            continue
        month, day = _month(m.group(1)), int(m.group(2))
        if not month or not 1 <= day <= 31:
            continue
        d = next_date(month, day, today)
        if d is None:
            continue
        days = (d - today).days
        when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
        age = ""
        y = _YEAR.search(text)
        if y and _BORN.search(text) and int(y.group(1)) < d.year:
            age = f", turns {d.year - int(y.group(1))}"
        item = f"{MONTHS[month - 1].capitalize()} {day} ({when}{age}): {text[:90]}"
        if item in seen:
            continue
        seen.add(item)
        out.append((days, item))
    out.sort(key=lambda x: x[0])
    return out[:limit]


def note(profile_lines: Iterable[str], now: Optional[dt.datetime] = None) -> str:
    """The line appended to the outgoing user message ('' when switched off)."""
    if not getattr(config, "CLOCK_NOTE", True):
        return ""
    now = now or dt.datetime.now()
    parts = [f"Right now: {now_text(now)}."]
    dates = dated_lines(profile_lines, now.date(), int(getattr(config, "CLOCK_DATES_MAX", 6)))
    if dates:
        parts.append("Dates in your memory, days already counted — use these numbers, don't work them out: "
                     + " · ".join(t for _, t in dates) + ".")
    return "[" + " ".join(parts) + " Mention the time or a date only if it matters to his question.]"


def days_ago(date_str: str, today: Optional[dt.date] = None) -> str:
    """'2026-10-12' → 'yesterday' / '5 days ago' / 'today' ('' when unparseable)."""
    try:
        d = dt.date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return ""
    n = ((today or dt.date.today()) - d).days
    if n < 0:
        return ""
    return "today" if n == 0 else "yesterday" if n == 1 else f"{n} days ago"
