"""
The pre-A10.4 Memory-tab operations still on the wire: memory_overview (also the
"Remembered" toast + its Undo fallback), memory_chat (View transcript),
memory_replace and memory_delete. The A10.4 tab itself lives in memtab.py.

Moved out of memory.py (A4 O4 split); same functions, same log lines.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import List, Tuple
from . import profile
from .memory import _archive, _conversation_files, _lock, _paths, _profile, _profile_log, _read, ensure_dirs, recent_episodes_text

log = logging.getLogger("ora.memory")


def _flat_facts(prof) -> List[Tuple[str, int, "profile.Line"]]:
    """Every profile line except How to talk to me, in file order — the
    Memory tab's Facts list until A10.4 rebuilds it."""
    return [(s, i, l) for s, ls in prof.sections.items() if s != profile.TALK for i, l in enumerate(ls)]


def overview() -> dict:
    """Everything the Memory panel shows, in one call."""
    ensure_dirs()
    p = _paths()
    chats = []
    for f in _conversation_files(include_current=True):
        try:
            lines = [l for l in _read(f).splitlines() if l.strip()]
            stamp = f.stem.replace("chat-", "")
            chats.append({
                "name": f.name,
                "stamp": stamp,
                "turns": len(lines),
                "current": f.name == p["current"].name,
            })
        except Exception:
            continue
    chats.reverse()   # newest first
    prof = _profile()
    return {
        "facts": [{"date": l.date, "text": f"{s} · {l.text}", "section": s} for s, _, l in _flat_facts(prof)],
        "personality": [{"date": l.date, "text": l.text} for l in prof.lines(profile.TALK)],
        "summary": recent_episodes_text(8, 4000).replace("\n", "\n\n"),
        "summary_readonly": True,
        "chats": chats,
    }


def read_chat(name: str) -> List[dict]:
    """Full transcript of one session. Name is validated hard — it comes
    from the browser."""
    if not re.fullmatch(r"chat-\d{8}-\d{6}\.jsonl", name or ""):
        return []
    path = _paths()["conversations"] / name
    out = []
    for line in _read(path).splitlines():
        try:
            rec = json.loads(line)
            out.append({"t": rec.get("t", ""), "user": rec.get("user", ""),
                        "assistant": rec.get("assistant", "")})
        except Exception:
            continue
    return out


def delete_entry(kind: str, index: int) -> bool:
    """Remove one profile line by its Memory-panel index."""
    try:
        path = _paths()["profile"]
        with _lock:
            prof = _profile()
            if kind == "personality":
                section, i = profile.TALK, index
            elif kind == "fact":
                flat = _flat_facts(prof)
                if not (0 <= index < len(flat)):
                    return False
                section, i, _ = flat[index]
            else:
                return False
            gone = profile.remove(path, section, i)
        if gone is None:
            return False
        _profile_log(section, gone.text, "memory tab", "forget")
        log.info("memory deleted (%s): %s", section, gone.text[:80])
        return True
    except Exception:
        log.exception("could not delete a profile line")
        return False


def replace_section(kind: str, text: str) -> bool:
    """Replace the editable lines of How to talk to me ('personality') or of
    every other section ('fact' — lines may start 'Section · '). The summary
    is built from episodes now and is read-only."""
    if kind not in ("personality", "fact"):
        log.info("memory: %s is built from episodes now — edit episodes in the Memory tab (A10.4)", kind)
        return False
    ensure_dirs()
    entries = []
    for raw in (text or "").splitlines():
        raw = raw.strip().lstrip("-").strip()
        if not raw:
            continue
        if kind == "personality":
            entries.append((profile.TALK, raw))
            continue
        m = re.match(r"^([A-Za-z &]+?)\s*[·:]\s+(.+)$", raw)
        sec = profile.canon(m.group(1)) if m else ""
        if m and sec in profile.SECTIONS:
            entries.append((sec, m.group(2)))
        else:
            entries.append((profile.best_section(raw), raw))
    try:
        sections = [profile.TALK] if kind == "personality" else [s for s in _profile().sections if s != profile.TALK]
        n = profile.replace_lines(_paths()["profile"], sections, entries, "memory tab")
    except Exception:
        log.exception("could not rewrite profile.md")
        return False
    log.info("memory section replaced (%s): %d line(s)", kind, n)
    return True


def delete_chat(name: str) -> bool:
    """Delete one past conversation. The live session's transcript and the
    summary state both stay consistent."""
    if not re.fullmatch(r"chat-\d{8}-\d{6}\.jsonl", name or ""):
        return False
    p = _paths()
    if name == p["current"].name:
        return False    # never delete the conversation being written
    path = p["conversations"] / name
    with _lock:
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except Exception:
            log.exception("could not delete %s", name)
            return False
    db = _archive["db"]
    if db is not None:
        try:
            n = db.forget_session(Path(name).stem)
            idx = _archive["index"]
            if idx is not None and _archive["model"]:
                ids, mat = db.load_vectors("turn", _archive["model"])   # rebuild RAM index from what's left
                idx.replace(ids, mat)
            log.info("archive: %d exchange(s) of %s forgotten", n, name)
        except Exception:
            log.exception("archive: could not forget %s", name)
    log.info("chat deleted: %s", name)
    return True
