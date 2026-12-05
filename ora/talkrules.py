"""A14 — Grant's "How to talk to me" rules, enforced on everything ORA says.

One stream filter over a typed LM Studio stream (("text", delta), …) — used for
plain local replies, vision answers and Claude's spoken answers:

1. address words ("…, man." / "Dude, …") are removed — only as an address,
   never as a noun ("the man in the picture" stays);
2. closing questions are kept by default (strip_q=False) so she can stay inquisitive;
   pass strip_q=True to drop a trailing "?" sentence the old A14 way;
3. a hard sentence cap (plain chat, from settings) — lifted when Grant asks for length
   ("tell me more", "explain", "walk me through", "story", …).

The first sentence streams live (only a few characters that could start an
address word are held), so first audio is unchanged; later sentences are
released whole (they render while the first one plays). What the filter lets
through is exactly what is shown, spoken and kept in history.
"""
from __future__ import annotations

import re
from typing import Optional

from . import config

SENT_END = re.compile(r"(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<!\bvs)(?<!\betc)[.!?]+[\"'”’)\]]*(?=\s)")
LIFT_RX = re.compile(
    r"\b(?:tell me more|more about (?:that|it|this)|go on|keep going|more detail|in detail|detailed|details|explain|"
    r"walk me through|step by step|break (?:it|that) down|(?:tell|read) me a story|a story|story about|"
    r"long version|longer|go deeper|elaborate|everything (?:about|you know)|the whole thing|list (?:all|every))\b", re.I)


def words() -> list[str]:
    raw = getattr(config, "TALK_BANNED_ADDRESS", "man, dude, buddy, bro, pal")
    return [w.strip().lower() for w in (raw.split(",") if isinstance(raw, str) else raw) if w and w.strip()]


def lifted(user_text: str) -> bool:
    """Grant asked for a long answer → no sentence cap this turn."""
    return bool(LIFT_RX.search(user_text or ""))


def _alt() -> str:
    return "|".join(re.escape(w) for w in words()) or r"(?!x)x"


def _cap1(s: str) -> str:
    i = len(s) - len(s.lstrip())
    return s[:i] + s[i:i + 1].upper() + s[i + 1:] if s[i:i + 1] else s


def clean(s: str, at_start: bool) -> str:
    """Remove address words from a complete piece of text."""
    w = _alt()
    s = re.sub(rf",\s*(?:{w})\b\s*(?=[,.!?;:…]|$)", "", s, flags=re.I)
    if at_start:
        m = re.match(rf"(\s*)(?:hey\s+)?(?:{w})\s*[,!]\s*", s, flags=re.I)
        if m:
            s = m.group(1) + _cap1(s[m.end():])
    return s


def text_form(text: str, cap: int = 0, *, strip_q: bool = True) -> str:
    """Whole-text version (tests, logged replies made outside a stream)."""
    import asyncio

    async def one():
        yield ("text", text)

    async def run():
        out = ""
        async for ev in apply(one(), cap=cap, strip_q=strip_q):
            out += ev[1]
        return out
    return asyncio.run(run())


class _State:
    def __init__(self, cap: int, strip_q: bool, info: dict):
        self.cap, self.strip_q, self.info = cap, strip_q, info
        self.pend = ""        # text not yet released
        self.cur = ""         # released part of the first sentence (it streams live)
        self.idx = 0          # index of the sentence being built
        self.n_out = 0        # sentences released
        self.held: Optional[str] = None   # a question waiting to see whether more follows
        self.stop = False
        self.capnext = False  # an address word opened the reply → capitalise what follows

    # ---- one complete sentence
    def complete(self, piece: str, out: list) -> None:
        if self.idx == 0:
            txt = clean(piece, at_start=(self.cur == ""))
            if self.capnext and self.cur == "":
                txt, self.capnext = _cap1(txt), False
            if self.cur == "" and not txt.strip():
                return                                    # the "sentence" was only an address word
            out.append(txt)
            self.cur = ""
            self.idx = 1
            self.n_out = 1
            if self.cap and self.n_out >= self.cap:
                self.stop = True
            return
        s = clean(piece, at_start=True)
        self.idx += 1
        if not s.strip():
            return
        if self.held is not None:                         # the held question wasn't the last sentence
            if self.cap and self.n_out + 1 >= self.cap:   # …but under the cap it would be → drop it, stop
                self.held = None
                self.info["dropped_q"] = True
                self.stop = True
                return
            out.append(self.held)
            self.n_out += 1
            self.held = None
        if self.strip_q and s.rstrip().rstrip("\"'”’)]").endswith("?"):
            self.held = s
            return
        out.append(s)
        self.n_out += 1
        if self.cap and self.n_out >= self.cap:
            self.stop = True

    # ---- release what is safe of the first sentence while it streams
    def stream_first(self, out: list) -> None:
        p = self.pend
        ws = words()
        if self.cur == "":
            s = p.lstrip()
            lead = p[:len(p) - len(s)]
            low = s.lower()
            if not s or (len(s) <= 6 and any(w.startswith(low) or ("hey " + w).startswith(low) for w in ws)):
                return                                    # could still become "Man, …" / "Hey dude, …"
            m = re.match(rf"(?:hey\s+)?(?:{_alt()})\b", s, re.I)
            if m:
                rest = s[m.end():]
                if not rest:
                    return
                if rest[0] in ",!":
                    rest = rest[1:].lstrip()
                    if not rest:
                        self.pend = lead
                        self.capnext = True
                        return
                    p = lead + _cap1(rest)
            elif self.capnext:
                p = _cap1(s)                                   # the address word and its space are gone
                self.capnext = False
        p = re.sub(rf",\s*(?:{_alt()})\b\s*(?=[,.!?;:…])", "", p, flags=re.I)
        hold = len(p)
        e = re.search(r"[.!?]+[\"'”’)\]]*$", p)               # a sentence end not yet followed by a space:
        if e:                                                   # hold it, or the sentence count goes wrong
            hold = e.start()
        k = p.rfind(",", 0, hold)
        if k >= 0:
            t2 = p[k + 1:].lstrip().lower()
            if len(t2) <= 6 and (t2 == "" or any(w.startswith(t2) or re.fullmatch(re.escape(w) + r"\s*", t2) for w in ws)):
                hold = k
        if hold > 0:
            self.cur += p[:hold]
            out.append(p[:hold])
        self.pend = p[hold:]

    def step(self, final: bool) -> list:
        out: list = []
        while not self.stop:
            m = SENT_END.search(self.pend)
            if m is None:
                if final:
                    if self.pend.strip():
                        piece, self.pend = self.pend, ""
                        if self.idx == 0 or not piece.rstrip().endswith("?") or self.n_out == 0:
                            self.complete(piece, out)
                        else:
                            self.info["dropped_q"] = True
                    break
                if self.idx == 0:
                    self.stream_first(out)
                break
            piece, self.pend = self.pend[:m.end()], self.pend[m.end():]
            self.complete(piece, out)
        if final and self.held is not None:
            if self.n_out == 0:
                out.append(self.held)
            else:
                self.info["dropped_q"] = True
            self.held = None
        return out


async def apply(events, *, cap: int = 0, strip_q: bool = False, info: Optional[dict] = None):
    """Filter a typed stream. cap 0 = no sentence cap. `info` gets cut / dropped_q."""
    info = info if info is not None else {}
    info.setdefault("cut", False)
    info.setdefault("dropped_q", False)
    st = _State(int(cap or 0), strip_q, info)
    try:
        async for ev in events:
            if ev[0] != "text":
                yield ev
                continue
            st.pend += ev[1]
            for t in st.step(False):
                if t:
                    yield ("text", t)
            if st.stop:
                info["cut"] = True                         # the model was still talking
                return
        for t in st.step(True):
            if t:
                yield ("text", t)
    finally:
        if hasattr(events, "aclose"):
            try:
                await events.aclose()
            except Exception:
                pass


def plain_cap(user_text: str) -> int:
    """Sentence cap for a plain local reply to this line (0 = none)."""
    if not getattr(config, "TALK_RULES", True):
        return 0
    return 0 if lifted(user_text) else int(getattr(config, "TALK_MAX_SENTENCES", 2) or 0)
