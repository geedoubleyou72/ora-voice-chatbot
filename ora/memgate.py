"""A14 — topics ORA brings up only when Grant does.

Lines and sentences about a gated topic stay in memory (profile.md, episodes,
ora.db — nothing is deleted) but are left out of everything ORA reads on every
turn: the always-on profile block, the episode summaries in the prompt, recall
hits, mid-chat callbacks and the greeting thread. When Grant's own line raises
the topic, recall brings them back for that turn as usual.

The filter is static (same words every turn), so LM Studio's prompt cache is
unaffected.
"""
from __future__ import annotations

import re
from typing import Optional

from . import config

# word families per topic (whole words; plural / -ing forms included)
TOPICS = {
    "drinking": (r"drink\w*|drank|drunk\w*|beers?|alcohol\w*|vodka|whiske?y|wines?|liquor|booze\w*|boozing|"
                 r"sober\w*|sobriety|hangovers?|hungover|tipsy|buzzed|shots? of"),
}

_cache: dict = {"key": None, "rx": None}


def active() -> list:
    raw = getattr(config, "MEMORY_GATED_TOPICS", "drinking")
    names = [t.strip().lower() for t in (raw.split(",") if isinstance(raw, str) else raw) if t and t.strip()]
    return [n for n in names if n in TOPICS]


def _rx() -> Optional[re.Pattern]:
    names = tuple(active())
    if _cache["key"] != names:
        _cache["key"] = names
        _cache["rx"] = re.compile(r"\b(?:" + "|".join(TOPICS[n] for n in names) + r")\b", re.I) if names else None
    return _cache["rx"]


def touches(text: str) -> bool:
    """Does this text mention a gated topic?"""
    rx = _rx()
    return bool(rx and text and rx.search(text))


def raised(text: str) -> bool:
    """Did Grant's own line bring a gated topic up? (then memory about it is fair game)"""
    return touches(text)


def strip_lines(block: str) -> str:
    """Drop every line of a profile block that touches a gated topic; drop a
    '## Section' header left with no lines."""
    if not block or _rx() is None:
        return block
    out: list[str] = []
    for line in block.splitlines():
        if line.startswith("## "):
            out.append(line)
            continue
        if touches(line):
            continue
        out.append(line)
    clean: list[str] = []
    for i, line in enumerate(out):
        if line.startswith("## ") and (i + 1 >= len(out) or out[i + 1].startswith("## ")):
            continue
        clean.append(line)
    return "\n".join(clean)


_SENT = re.compile(r"[^.!?;]+[.!?;]*\s*")


def strip_text(text: str) -> str:
    """Drop the sentences of a summary that touch a gated topic."""
    if not text or not touches(text):
        return text
    keep = [s for s in _SENT.findall(text) if not touches(s)]
    return "".join(keep).strip()
