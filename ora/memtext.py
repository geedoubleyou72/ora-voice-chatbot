"""
The spoken "remember" keyword and ORA's spoken receipts — pure text, no state.

Moved out of memory.py (A4 O4 split). memory.py re-exports extract / is_recall /
classify / confirmation_line / _echo / _swap_person, so callers are unchanged.
"""
from __future__ import annotations

import re
from typing import Optional
from . import config

# ================================================================ keyword ====
# Whisper rarely hands us "remember ..." as the first word. Real transcripts
# (2026-09-22) that the old start-anchored trigger missed:
#   "or I want you to remember that your favorite color is blue"
#   "Aura always remember to give me a quick to the point ... response"
#   "No, it's not what I want. Or I want you to remember that ..."
#   "Yeah, I'd like you to remember to be relaxed ..."
# So: split into sentences, peel filler/name/polite lead-ins, then look for a
# remember-verb at the head of what's left.
_FILLER = re.compile(
    r"^(?:(?:ora|aura|orah|or a|ok(?:ay)?|alright|all right|yeah|yes|yep|no|nope|so|and|or|but|well|"
    r"hey|um+|uh+|also|now|then|listen|look|actually|please)\b[\s,.!-]*)+",
    re.IGNORECASE,
)
_ASK = re.compile(
    r"^(?:(?:i\s+(?:want|need|would\s+like)|i'?d\s+like|i'?m\s+asking)\s+you\s+to|"
    r"(?:you\s+(?:need|have|got|gotta|should|must)\s+(?:to\s+)?)|"
    r"(?:can|could|will|would)\s+you|make\s+sure\s+(?:you\s+|to\s+)?|go\s+ahead\s+and|please)\s*",
    re.IGNORECASE,
)
_VERB = re.compile(
    r"^(?:always\s+|please\s+|permanently\s+)*"
    r"(?:remember|memorize|don'?t\s+(?:ever\s+)?forget|never\s+forget|keep\s+in\s+mind|save\s+(?:this|that)\s+to\s+(?:your\s+)?memory|note)"
    r"(?:\s+(?P<demonstrative>this|that)\b)?[\s:,.!-]*(?P<content>.*)$",
    re.IGNORECASE | re.DOTALL,
)

# Bare "remember X" is conversational when X opens like a question or a
# shared-past reference: "remember when we...". Those go to the LLM.
_CONVERSATIONAL = re.compile(
    r"^(when|what|how|why|where|who|whether|if|back|last|the\s+time|anything|me)\b",
    re.IGNORECASE,
)

# Content about ORA itself (or an instruction to her) goes to personality.md,
# everything else about Grant/the world goes to facts.md.
_PERSONALITY = re.compile(
    r"^(?:that\s+)?(?:you(?:'re|r|rs|rself)?\b|all\s+your\b|to\s+\w+|not\s+to\b|never\b|always\b|"
    r"i\s+(?:just\s+)?(?:want|need)\s+you\s+to\b|it'?s\s+ok(?:ay)?\s+(?:for\s+you\s+)?to\b)"
    r"|\byour\s+(?:personality|responses?|answers?|replies|tone|voice|name|style|attitude)\b",
    re.IGNORECASE,
)


def classify(content: str) -> str:
    return "personality" if _PERSONALITY.search(content or "") else "fact"


# "What do you remember?" — read memory straight off disk, no LLM.
_RECALL = re.compile(
    r"^(?:what\s+(?:do|did)\s+you\s+remember(?:\s+about\s+me)?|what(?:'s|\s+is)\s+in\s+your\s+memory|"
    r"what\s+have\s+i\s+(?:told|asked)\s+you\s+to\s+remember|(?:read|list|tell)\s+(?:me\s+)?(?:your|what'?s\s+in\s+your)\s+memory|"
    r"what\s+do\s+you\s+know\s+about\s+me)\b",
    re.IGNORECASE,
)

_SENT = re.compile(r"(?<=[.!?])\s+")


def _peel(sentence: str) -> str:
    t = sentence.strip()
    for _ in range(3):
        t2 = _ASK.sub("", _FILLER.sub("", t)).strip()
        if t2 == t:
            break
        t = t2
    return t


def extract(text: str) -> Optional[str]:
    """The thing to remember, if `text` holds a memory command. Else None."""
    if not getattr(config, "MEMORY_ENABLED", True):
        return None
    sents = [x for x in _SENT.split((text or "").strip()) if x.strip()]
    for i, sent in enumerate(sents):
        if re.search(r"\b(?:do|did|can|could)\s+you\s+remember\b", sent, re.I) and sent.rstrip().endswith("?"):
            continue                                   # "do you remember what I said?" is a question
        m = _VERB.match(_peel(sent))
        if not m:
            continue
        content = m.group("content").strip().strip('"').strip()
        rest = " ".join(sents[i + 1:]).strip()        # the instruction often runs on: "...remember that X. So if I ask, do Y."
        content = f"{content} {rest}".strip() if content else rest
        content = re.sub(r"^that\s+", "", content, flags=re.I).strip().rstrip(" .!").strip()
        if len(content) < 3:
            continue
        if not m.group("demonstrative") and _CONVERSATIONAL.match(content):
            continue
        if content.endswith("?"):
            continue
        return content
    return None


def is_recall(text: str) -> bool:
    return bool(getattr(config, "MEMORY_ENABLED", True) and _RECALL.match(_peel((text or "").strip())))


# ============================================================ confirmation ===
_SWAP = {"i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
         "i'm": "you're", "i've": "you've", "i'll": "you'll", "i'd": "you'd",
         "your": "my", "yours": "mine", "yourself": "myself",
         "you're": "I'm", "you've": "I've", "you'll": "I'll", "you'd": "I'd"}
_SUBJ_BEFORE = {"", "if", "when", "so", "and", "or", "but", "that", "because", "then", "whenever", "unless", "until", "while"}


def _swap_person(text: str) -> str:
    """Grant's words → ORA's point of view, one pass so I↔you don't collide."""
    text = re.sub(r"\byou\s+are\b", "ZQYOUAREQZ", text, flags=re.I)
    text = re.sub(r"\byou\s+were\b", "ZQYOUWEREQZ", text, flags=re.I)
    text = re.sub(r"\bI\s+am\b", "ZQIAMQZ", text)
    text = re.sub(r"\bI\s+was\b", "ZQIWASQZ", text)
    out, prev = [], ""
    for tok in re.findall(r"[A-Za-z']+|[^A-Za-z']+", text):
        low = tok.lower()
        if low == "you":
            rep = "I" if prev in _SUBJ_BEFORE else "me"
        elif low in _SWAP:
            rep = _SWAP[low]
        else:
            rep = tok
        if rep != tok and tok[:1].isupper() and low != "i" and rep != "I":
            rep = rep[:1].upper() + rep[1:]
        out.append(rep)
        if re.match(r"[A-Za-z']", tok):
            prev = low
        elif re.search(r"[.!?,;]", tok):
            prev = ""
    res = "".join(out)
    return (res.replace("ZQYOUAREQZ", "I am").replace("ZQYOUWEREQZ", "I was")
               .replace("ZQIAMQZ", "you are").replace("ZQIWASQZ", "you were"))


def _echo(kind: str, c: str) -> str:
    """Turn the stored line into ORA's point of view for the spoken receipt."""
    c = _swap_person(c)
    first = c.split(" ", 1)[0]
    if first.lower() in {"your", "you", "you're", "you've", "you'll", "yours", "my", "me"}:
        c = first.lower() + c[len(first):]
    if kind == "personality":
        c = re.sub(r"^to\s+not\s+", "I won't ", c, flags=re.I)
        c = re.sub(r"^to\s+", "I'll ", c, flags=re.I)
    return c


def confirmation_line(kind: str, content: str = "") -> str:
    """Spoken proof of the save — echoes what actually went to disk."""
    c = (content or "").strip().rstrip(".")
    if len(c) > 110:
        c = c[:107].rsplit(" ", 1)[0] + "..."
    if not c:
        return "Saved to memory."
    c = _echo(kind, c)
    if kind == "personality":
        return f"Saved to memory. From now on, {c}."
    return f"Saved to memory: {c}."
