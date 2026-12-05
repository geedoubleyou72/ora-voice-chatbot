"""
A10 L3 + L5 — memory/profile.md, ORA's picture of Grant. Plain text, notepad-
editable, and the source of truth: the Memory tab, "remember …", the episode
builder's learned lines and the measured interaction stats all write here.

    # header comments (regenerated)
    ## Basics
    - Lives in Exampletown, Texas  ‹2026-10-09 · interview›
    - Goes by Grant                                  (no tag = written by hand)

Sections (fixed order, unknown sections he adds by hand are kept at the end):
Basics · Work · People · Daily routine · Health & fitness habits · Faith ·
Hobbies & projects · Tastes · Goals · How to talk to me · Interaction patterns.

CORE (Basics, How to talk to me, Interaction patterns, People) always rides in
the system prompt; the rest arrives by recall (A10.3) — until then a capped
"extra" block carries it (config.PROFILE_EXTRA_CHARS).

Nothing here may raise into the voice loop — memory.py wraps every call.
"""
from __future__ import annotations

import datetime as _dt
import logging
import os
import re
import shutil
import statistics
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger("ora.profile")

SECTIONS = ["Basics", "Work", "People", "Daily routine", "Health & fitness habits", "Faith",
            "Hobbies & projects", "Tastes", "Goals", "How to talk to me", "Interaction patterns"]
CORE = ("Basics", "How to talk to me", "Interaction patterns", "People")
TALK = "How to talk to me"
PATTERNS = "Interaction patterns"
LEARNABLE = [s for s in SECTIONS if s != PATTERNS]        # the 8B may file into these; patterns are measured only

HEADER = (
    "# ORA — what I know about you. Plain text: add, edit or delete lines freely (notepad is fine).\n"
    "# One fact per line under its section. The tag at the end ‹date · source› says when and where ORA\n"
    "# learned it; a line without a tag counts as written by you. Lines under 'Interaction patterns' tagged\n"
    "# 'measured' are recomputed from your conversations — edit them and drop the tag to keep your version.\n"
)

_lock = threading.RLock()
_TAG = re.compile(r"\s*‹\s*([^›]*?)\s*›\s*$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_OLD_DATED = re.compile(r"^-?\s*\((\d{4}-\d{2}-\d{2})\)\s*")       # facts.md / personality.md line format


def today() -> str:
    return _dt.date.today().isoformat()


# ================================================================== model ====
@dataclass
class Line:
    text: str
    date: str = ""
    source: str = ""

    def render(self) -> str:
        tag = " · ".join(x for x in (self.date, self.source) if x)
        return f"- {self.text}  ‹{tag}›" if tag else f"- {self.text}"


@dataclass
class Profile:
    sections: Dict[str, List[Line]] = field(default_factory=lambda: {s: [] for s in SECTIONS})

    def lines(self, section: str) -> List[Line]:
        return self.sections.setdefault(canon(section), [])

    def all(self) -> List[Tuple[str, Line]]:
        return [(s, l) for s, ls in self.sections.items() for l in ls]

    def count(self) -> int:
        return sum(len(v) for v in self.sections.values())


def canon(name: str) -> str:
    """Map a heading (any case, '&' or 'and', trailing colon) to its section name."""
    n = re.sub(r"\s+", " ", (name or "").strip().strip(":#").strip())
    key = n.lower().replace(" and ", " & ")
    for s in SECTIONS:
        if s.lower() == key:
            return s
    aliases = {"health": "Health & fitness habits", "fitness": "Health & fitness habits", "health & fitness":
               "Health & fitness habits", "hobbies": "Hobbies & projects", "projects": "Hobbies & projects",
               "routine": "Daily routine", "likes": "Tastes", "preferences": "Tastes", "family": "People",
               "how to talk": TALK, "talk": TALK, "personality": TALK, "patterns": PATTERNS, "about": "Basics"}
    return aliases.get(key, n or "Basics")


def parse_line(raw: str) -> Optional[Line]:
    s = raw.strip()
    if not s or s.startswith("#"):
        return None
    s = re.sub(r"^[-*•]\s*", "", s)
    date = source = ""
    m = _TAG.search(s)
    if m:
        s = s[:m.start()].rstrip()
        parts = [p.strip() for p in m.group(1).split("·")]
        if parts and _DATE.match(parts[0]):
            date, parts = parts[0], parts[1:]
        source = " · ".join(p for p in parts if p)
    else:
        m = _OLD_DATED.match(raw.strip())
        if m:
            date, s = m.group(1), raw.strip()[m.end():].strip()
    s = s.strip()
    return Line(s, date, source) if s else None


def parse(text: str) -> Profile:
    prof = Profile()
    cur = "Basics"
    for raw in (text or "").splitlines():
        st = raw.strip()
        if st.startswith("##"):
            cur = canon(st.lstrip("#"))
            prof.sections.setdefault(cur, [])
            continue
        ln = parse_line(raw)
        if ln:
            prof.lines(cur).append(ln)
    return prof


def render(prof: Profile) -> str:
    out = [HEADER]
    order = SECTIONS + [s for s in prof.sections if s not in SECTIONS]
    for s in order:
        out.append(f"## {s}")
        out.extend(l.render() for l in prof.sections.get(s, []))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def load(path: Path) -> Profile:
    try:
        return parse(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Profile()


def save(path: Path, prof: Profile, *, retries: int = 8) -> None:
    """Atomic: write a sibling temp file, flush it to disk, then replace.
    O4 #12: fsync so a power cut can't leave an empty profile.md, and retry the
    replace — Windows Defender / OneDrive / an open editor briefly lock the file
    (PermissionError), which used to crash the turn."""
    import time
    path = Path(path)
    tmp = path.with_suffix(".md.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(render(prof))
        f.flush()
        os.fsync(f.fileno())
    delay = 0.05
    for attempt in range(retries + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == retries:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.4)


def ensure(path: Path) -> None:
    if not Path(path).exists():
        save(path, Profile())


# ============================================================ similarity ====
_STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those i me my mine you your he him his she her they them their we us our grant ora user
has have had do does did not no very really just so too also than then there here about into over under
likes like loves love wants want""".split())


def words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", (text or "").lower()):
        w = w.strip("'")
        if len(w) < 2 or w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def similar(a: str, b: str, threshold: float = 0.75) -> bool:
    wa, wb = set(words(a)), set(words(b))
    if not wa or not wb:
        return (a or "").strip().lower() == (b or "").strip().lower()
    if wa <= wb or wb <= wa:
        return min(len(wa), len(wb)) >= max(1, round(0.6 * max(len(wa), len(wb))))
    return len(wa & wb) / len(wa | wb) >= threshold


def find_similar(prof: Profile, text: str) -> Optional[Tuple[str, int]]:
    for s, ls in prof.sections.items():
        for i, l in enumerate(ls):
            if similar(l.text, text):
                return s, i
    return None


# ============================================================ section guess ===
_RULES: List[Tuple[str, re.Pattern]] = [
    (TALK, re.compile(r"\b(call me|address me|talk to me|speak to me|respond(?:ing)? to me|answer me|reply to me|"
                      r"talk like|your (?:answers?|repl(?:y|ies)|responses?|tone|voice)|curse|cuss|swear)\b|"
                      r"^\s*(?:don'?t|do not|never|always|stop) (?:call|address|ask|say|use|tell|talk|answer|respond)", re.I)),
    ("People", re.compile(r"\b(wife|husband|son|daughter|kids?|children|mom|mother|dad|father|brother|sister|"
                          r"friend|family|grand(?:son|daughter|ma|pa)|uncle|aunt|cousin|neighbou?r|dog|cat)\b", re.I)),
    ("Faith", re.compile(r"\b(god|church|pray(?:er|s|ing)?|faith|bible|jesus|christ|lord|scripture|worship)\b", re.I)),
    ("Work", re.compile(r"\b(work(?:s|ing)? (?:at|for|as)|job|sales|client|customer|office|career|boss|"
                        r"meeting|quota|coworker|colleague)\b", re.I)),
    ("Health & fitness habits", re.compile(r"\b(workout|gym|exercis\w*|lift(?:s|ing)?|run(?:s|ning)?|walk(?:s|ing)?|"
                                           r"diet|protein|steps|cardio|fitness|weights?)\b", re.I)),
    ("Daily routine", re.compile(r"\b(morning|wake[s]? up|bed ?time|go(?:es)? to bed|routine|every day|daily|"
                                 r"evenings?|lunch|breakfast|dinner|commute)\b", re.I)),
    ("Hobbies & projects", re.compile(r"\b(3d|print(?:er|ing)?|blender|drone|photo\w*|music|suno|midjourney|"
                                      r"project|build(?:ing)?|restor\w*|car|solstice|hobby|hobbies|novel|shop)\b", re.I)),
    ("Goals", re.compile(r"\b(goal|plans? to|hope[s]? to|wants? to|dream|someday|trying to|aim)\b", re.I)),
    ("Tastes", re.compile(r"\b(favou?rite|likes?|loves?|hates?|prefers?|enjoys?|can'?t stand|dislikes?|into)\b", re.I)),
]


def best_section(text: str) -> str:
    for name, rx in _RULES:
        if rx.search(text or ""):
            return name
    return "Basics"


# ================================================================ editing ====
def add(path: Path, section: str, text: str, source: str, date: Optional[str] = None) -> Tuple[bool, str]:
    """Append one line unless something similar is already anywhere in the
    profile. Returns (added, section it is in)."""
    text = re.sub(r"\s+", " ", (text or "").strip()).rstrip(".") if text else ""
    if not text:
        return False, section
    section = canon(section)
    with _lock:
        prof = load(path)
        hit = find_similar(prof, text)
        if hit:
            return False, hit[0]
        prof.lines(section).append(Line(text, date or today(), source))
        save(path, prof)
    return True, section


def remove(path: Path, section: str, index: int) -> Optional[Line]:
    with _lock:
        prof = load(path)
        ls = prof.sections.get(canon(section), [])
        if not (0 <= index < len(ls)):
            return None
        gone = ls.pop(index)
        save(path, prof)
    return gone


def remove_text(path: Path, text: str) -> Optional[Tuple[str, Line]]:
    """Remove the line most like `text` (voice 'that's wrong', A10.4)."""
    with _lock:
        prof = load(path)
        hit = find_similar(prof, text)
        if not hit:
            return None
        gone = prof.sections[hit[0]].pop(hit[1])
        save(path, prof)
    return hit[0], gone


def replace_lines(path: Path, sections: Sequence[str], entries: Iterable[Tuple[str, str]], source: str) -> int:
    """Replace every line of `sections` with `entries` [(section, text)].
    A line whose text matches an existing one keeps its date/source; new ones
    get today + `source`. Returns lines written."""
    with _lock:
        prof = load(path)
        old = {l.text.strip().lower(): l for s in sections for l in prof.sections.get(canon(s), [])}
        for s in sections:
            prof.sections[canon(s)] = []
        n = 0
        for s, t in entries:
            t = (t or "").strip()
            if not t:
                continue
            prof.lines(s).append(old.get(t.lower()) or Line(t, today(), source))
            n += 1
        save(path, prof)
    return n


def replace_source(path: Path, section: str, source: str, texts: Sequence[str],
                   date: Optional[str] = None) -> List[str]:
    """A10.2b: swap the lines of `section` that came from `source` (e.g. a
    section's interview distill) for `texts`. Lines from anywhere else stay;
    a new text already said elsewhere in the profile is skipped. Returns the
    texts written."""
    section = canon(section)
    with _lock:
        prof = load(path)
        prof.sections[section] = [l for l in prof.lines(section) if l.source != source]
        out: List[str] = []
        for t in texts:
            t = re.sub(r"\s+", " ", (t or "").strip()).rstrip(".")
            if not t or find_similar(prof, t):
                continue
            prof.lines(section).append(Line(t, date or today(), source))
            out.append(t)
        save(path, prof)
    return out


def set_measured(path: Path, lines: Sequence[str], date: Optional[str] = None) -> bool:
    """Replace the 'measured' lines under Interaction patterns; hand-written
    lines there stay. Returns True if the file changed."""
    with _lock:
        prof = load(path)
        keep = [l for l in prof.lines(PATTERNS) if not l.source.startswith("measured")]
        old = [l.text for l in prof.lines(PATTERNS) if l.source.startswith("measured")]
        if old == list(lines):
            return False
        prof.sections[PATTERNS] = keep + [Line(t, date or today(), "measured") for t in lines]
        save(path, prof)
    return True


# ============================================================== migration ===
def migrate(root: Path) -> Optional[dict]:
    """First boot after A10.2: fold personality.md → How to talk to me and
    facts.md → best-fit sections, then move the old files (and summary.md,
    which episodes replace) to memory/_pre_a10/. No-op once profile.md exists."""
    root = Path(root)
    path = root / "profile.md"
    if path.exists():
        return None
    prof = Profile()
    moved: List[str] = []
    counts = {"personality": 0, "facts": 0}
    for name, kind in (("personality.md", "personality"), ("facts.md", "facts")):
        f = root / name
        if not f.exists():
            continue
        for raw in f.read_text(encoding="utf-8").splitlines():
            ln = parse_line(raw)
            if not ln:
                continue
            ln.source = name
            ln.date = ln.date or today()
            sec = TALK if kind == "personality" else best_section(ln.text)
            if not find_similar(prof, ln.text):
                prof.lines(sec).append(ln)
                counts[kind] += 1
    save(path, prof)
    old = root / "_pre_a10"
    for name in ("personality.md", "facts.md", "summary.md"):
        f = root / name
        if f.exists():
            old.mkdir(exist_ok=True)
            shutil.move(str(f), str(old / name))
            moved.append(name)
    log.info("profile: created profile.md — %d personality line(s) → %s, %d fact(s) → best-fit sections; moved %s to %s",
             counts["personality"], TALK, counts["facts"], ", ".join(moved) or "nothing", old.name)
    return {**counts, "moved": moved}


# ================================================================= prompt ====
def _block(prof: Profile, sections: Sequence[str], cap: int) -> str:
    """Sections as '## Name' + '- text' (tags dropped), newest lines kept when
    over `cap` chars (oldest line of the biggest section goes first)."""
    secs = {s: [l.text for l in prof.sections.get(s, [])] for s in sections}
    secs = {s: v for s, v in secs.items() if v}

    def size() -> int:
        return sum(len(s) + 4 + sum(len(t) + 3 for t in v) for s, v in secs.items())

    while secs and size() > cap:
        big = max(secs, key=lambda s: sum(len(t) for t in secs[s]))
        secs[big].pop(0)
        if not secs[big]:
            del secs[big]
    return "\n".join(f"## {s}\n" + "\n".join(f"- {t}" for t in v) for s, v in secs.items())


def core_text(prof: Profile, cap: int = 4800) -> str:
    return _block(prof, CORE, cap)


def extra_text(prof: Profile, cap: int = 1500) -> str:
    if cap <= 0:
        return ""
    rest = [s for s in SECTIONS if s not in CORE] + [s for s in prof.sections if s not in SECTIONS]
    return _block(prof, rest, cap)


# ===================================================== L5 interaction stats ===
_CORRECTION = re.compile(r"^\s*(?:no[,.!]|nope\b|that'?s (?:not|wrong)|wrong\b|i said\b|not what i\b|"
                         r"you'?re wrong|that is not|i didn'?t say|stop\b)", re.I)


def _hour(ts: str) -> Optional[int]:
    try:
        return _dt.datetime.fromisoformat(ts).hour
    except Exception:
        return None


def interaction_patterns(rows: Sequence[dict], min_rows: int = 30) -> List[str]:
    """Measured, not guessed: barge-ins vs reply length, time of day, request
    length, corrections. `rows` = memdb.interaction_rows(). [] when too few."""
    rows = [r for r in rows if (r.get("user") or "").strip()]
    if len(rows) < min_rows:
        return []
    out: List[str] = []
    n = len(rows)
    wc = lambda t: len((t or "").split())  # noqa: E731

    known = [r for r in rows if r.get("barged_in") is not None]
    if len(known) >= 20:
        cut = [wc(r["assistant"]) for r in known if r["barged_in"]]
        full = [wc(r["assistant"]) for r in known if not r["barged_in"]]
        rate = len(cut) / len(known)
        if cut and full and rate >= 0.05:
            out.append(f"Talks over {rate:.0%} of replies; replies he cut off averaged {statistics.mean(cut):.0f} words "
                       f"vs {statistics.mean(full):.0f} for ones he let finish — keep spoken replies near "
                       f"{max(8, int(statistics.median(full)))} words")
        elif len(known) >= 20:
            out.append(f"Rarely talks over replies ({rate:.0%} of {len(known)} measured)")

    hours = [h for h in (_hour(r.get("ts", "")) for r in rows) if h is not None]
    if hours:
        bands = {"early morning (4–8 am)": range(4, 8), "morning (8 am–noon)": range(8, 12),
                 "afternoon (noon–5 pm)": range(12, 17), "evening (5–10 pm)": range(17, 22),
                 "late night (10 pm–4 am)": list(range(22, 24)) + list(range(0, 4))}
        share = {b: sum(1 for h in hours if h in rng) / len(hours) for b, rng in bands.items()}
        top = max(share, key=share.get)
        out.append(f"Talks to ORA most in the {top} — {share[top]:.0%} of {len(hours)} exchanges")

    lens = [wc(r["user"]) for r in rows]
    med = statistics.median(lens)
    style = "short bursts" if med <= 8 else "full sentences" if med <= 20 else "long, detailed requests"
    out.append(f"Speaks in {style} — median {med:.0f} words per request")

    corr = sum(1 for r in rows if _CORRECTION.match(r["user"] or ""))
    if corr:
        out.append(f"Corrects ORA on {corr / n:.0%} of turns ({corr} of {n}) — when he says no, drop the old answer "
                   f"and take his version")
    return out
