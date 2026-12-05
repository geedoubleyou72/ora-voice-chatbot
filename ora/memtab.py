"""
A10.4 — the Memory tab's data and every kind of forgetting.

    Memory tab (app.py ws "mem")      voice (session.py)
      profile  view / add / edit / delete      "that's wrong"        → remove_profile_text
      timeline sessions + episodes, edit       "forget that"         → forget_last
      search   keyword (+ meaning when ready)  "forget everything about X" → preview_about → forget_about
      forget   preview_about / forget_about / forget_turns / forget_session

Forgetting is complete, not cosmetic: the exchange leaves ora.db (row, full-text,
vector — and a tombstone so a re-import never brings it back), its line leaves
the jsonl transcript, profile lines learned from it (profile_log evidence) or
saved by it ("remember that …") leave profile.md, and the episode of a finished
conversation it belonged to is dropped so the idle worker rebuilds it from what
is left. In-RAM vector indexes are updated in place.

Everything here is blocking (run it in an executor) and never raises into the
caller — failures come back as {"ok": False, "error": "<plain words>"} and the
cause goes to the log.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Dict, Iterable, List, Optional, Sequence

from . import memlegacy, memory, memtext, profile

log = logging.getLogger("ora.memtab")

_SID = re.compile(r"chat-\d{8}-\d{6}")


def _db():
    return memory.archive_db()


def _fail(msg: str) -> dict:
    return {"ok": False, "error": msg}


# ==================================================================== profile ===
def profile_view() -> dict:
    """Every section of profile.md, in file order, lines addressed by (section, index)."""
    prof = memory._profile()
    out = []
    for name, lines in prof.sections.items():
        out.append({
            "name": name,
            "core": name in profile.CORE,
            "measured": name == profile.PATTERNS,
            "lines": [{"i": i, "text": l.text, "date": l.date, "source": l.source or "you wrote"}
                      for i, l in enumerate(lines)],
        })
    return {"ok": True, "sections": out, "count": prof.count(), "path": str(memory.profile_path())}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lstrip("-•*").strip()).rstrip(".")


def profile_op(op: str, section: str, index: int = -1, expect: str = "", text: str = "") -> dict:
    """add / edit / delete one profile line. `expect` is the text the tab showed —
    if profile.md changed underneath (notepad, the episode worker) the op is
    refused instead of hitting the wrong line."""
    path = memory.profile_path()
    sec = profile.canon(section)
    new = _clean(text)
    try:
        with profile._lock:
            prof = profile.load(path)
            lines = prof.sections.get(sec)
            if op == "add":
                if not new:
                    return _fail("Type something to add.")
                hit = profile.find_similar(prof, new)
                if hit:
                    return _fail(f"Already there under {hit[0]}: “{prof.sections[hit[0]][hit[1]].text}”.")
                prof.lines(sec).append(profile.Line(new, profile.today(), "you added"))
                profile.save(path, prof)
                memory._profile_log(sec, new, "memory tab", "add")
                log.info("memory tab: added [%s] %s", sec, new[:100])
                return {"ok": True, "op": op, "section": sec, "text": new}
            if lines is None or not (0 <= int(index) < len(lines)):
                return _fail("That line moved — the list was refreshed.")
            cur = lines[int(index)]
            if expect and cur.text != expect:
                return _fail("profile.md changed while you were looking — the list was refreshed.")
            if op == "delete":
                lines.pop(int(index))
                profile.save(path, prof)
                memory._profile_log(sec, cur.text, "memory tab", "forget")
                log.info("memory tab: deleted [%s] %s", sec, cur.text[:100])
                return {"ok": True, "op": op, "section": sec, "text": cur.text}
            if op == "edit":
                if not new:
                    return _fail("A line can't be empty — use delete instead.")
                if new == cur.text:
                    return {"ok": True, "op": op, "section": sec, "text": new, "unchanged": True}
                lines[int(index)] = profile.Line(new, profile.today(), "you edited")
                profile.save(path, prof)
                memory._profile_log(sec, f"{cur.text} → {new}", "memory tab", "correct")
                log.info("memory tab: edited [%s] %r → %r", sec, cur.text[:80], new[:80])
                return {"ok": True, "op": op, "section": sec, "text": new}
        return _fail(f"Unknown profile action “{op}”.")
    except Exception:
        log.exception("memory tab: profile %s failed (section %r, index %r)", op, section, index)
        return _fail("profile.md couldn't be written — is it open in another program? Details are in the log.")


def remove_profile_text(text: str, why: str = "you said that's wrong") -> Optional[dict]:
    """Remove the profile line saying `text` (exact first, then the closest
    match). → {"section", "text"} or None."""
    text = _clean(text)
    if not text:
        return None
    path = memory.profile_path()
    try:
        with profile._lock:
            prof = profile.load(path)
            for sec, lines in prof.sections.items():
                for i, l in enumerate(lines):
                    if l.text.strip().rstrip(".").lower() == text.lower():
                        lines.pop(i)
                        profile.save(path, prof)
                        memory._profile_log(sec, l.text, why, "forget")
                        log.info("profile: removed [%s] %s (%s)", sec, l.text[:100], why)
                        return {"section": sec, "text": l.text}
            got = profile.remove_text(path, text)
        if got:
            memory._profile_log(got[0], got[1].text, why, "forget")
            log.info("profile: removed [%s] %s (%s, closest match)", got[0], got[1].text[:100], why)
            return {"section": got[0], "text": got[1].text}
    except Exception:
        log.exception("profile: could not remove %r", text[:80])
    return None


# =================================================================== timeline ===
def timeline(offset: int = 0, limit: int = 30) -> dict:
    """Conversations newest first with their episode (title, summary, topics,
    open threads). Falls back to the transcript files when ora.db isn't open."""
    db = _db()
    cur = memory.current_session()
    limit = max(1, min(int(limit or 30), 200))
    if db is None:
        files = list(reversed(memory._conversation_files(include_current=True)))
        items = []
        for f in files[offset:offset + limit]:
            try:
                n = sum(1 for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip())
            except Exception:
                n = 0
            items.append({"id": f.stem, "started": _stamp_iso(f.stem), "turns": n, "current": f.stem == cur})
        return {"ok": True, "total": len(files), "offset": offset, "items": items, "archive": False}
    try:
        total, rows = db.timeline(limit, offset)
    except Exception:
        log.exception("memory tab: timeline query failed")
        return _fail("The memory database didn't answer. Details are in the log.")
    items = []
    for r in rows:
        items.append({
            "id": r["id"], "started": r.get("started") or _stamp_iso(r["id"]), "ended": r.get("ended") or "",
            "turns": r.get("turns") or 0, "current": r["id"] == cur,
            "episode_id": r.get("episode_id"), "title": r.get("title") or "", "summary": r.get("summary") or "",
            "topics": [t for t in (r.get("topics") or "").splitlines() if t.strip()],
            "decisions": [t for t in (r.get("decisions") or "").splitlines() if t.strip()],
            "open_threads": [t for t in (r.get("open_threads") or "").splitlines() if t.strip()],
        })
    return {"ok": True, "total": total, "offset": offset, "items": items, "archive": True}


def _stamp_iso(sid: str) -> str:
    m = re.fullmatch(r"chat-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})", sid or "")
    return f"{m[1]}-{m[2]}-{m[3]}T{m[4]}:{m[5]}:{m[6]}" if m else ""


def episode_edit(episode_id: int, title: str, summary: str) -> dict:
    db = _db()
    title, summary = (title or "").strip(), (summary or "").strip()
    if db is None:
        return _fail("The memory database isn't open.")
    if not title or not summary:
        return _fail("A summary needs a title and some text.")
    try:
        if not db.update_episode_text(int(episode_id), title[:200], summary[:4000]):
            return _fail("That summary is gone — it may have been rebuilt. The list was refreshed.")
    except Exception:
        log.exception("memory tab: episode %s edit failed", episode_id)
        return _fail("The summary couldn't be saved. Details are in the log.")
    memory.episodes_changed()
    log.info("memory tab: episode %s edited — %r", episode_id, title[:80])
    return {"ok": True, "episode_id": int(episode_id)}


# ===================================================================== search ===
def _profile_matches(words: Sequence[str], need_all: bool) -> List[dict]:
    if not words:
        return []
    pats = [_word_rx(w) for w in words]
    out = []
    for sec, lines in memory._profile().sections.items():
        for i, l in enumerate(lines):
            n = sum(1 for p in pats if p.search(l.text))
            if (n == len(pats)) if need_all else n:
                out.append({"section": sec, "i": i, "text": l.text, "date": l.date,
                            "source": l.source or "you wrote", "score": n})
    out.sort(key=lambda r: -r["score"])
    return out


def _word_rx(w: str) -> "re.Pattern":
    """Whole word and its family: truck ↔ trucks, russian ↔ russia (same prefix rule as the archive search)."""
    from .memdb import about_stem
    stem = re.sub(r"(?:es|s)$", "", w) if 4 < len(w) < 6 else about_stem(w)
    return re.compile(r"\b" + re.escape(stem) + r"\w{0,4}\b", re.I)


def _turn_out(r: dict) -> dict:
    return {"id": r["id"], "session": r["session_id"], "ts": r.get("ts") or "", "user": r.get("user") or "",
            "assistant": r.get("assistant") or "", "route": r.get("route") or "", "source": r.get("source") or ""}


def search(q: str, limit: int = 25) -> dict:
    """Memory › Search: keyword hits over exchanges, conversations and profile
    lines, plus meaning-based hits once the embedder is loaded."""
    from . import memdb
    t0 = time.perf_counter()
    q = (q or "").strip()[:200]
    words = memdb.about_words(q)
    if not words:
        return {"ok": True, "q": q, "profile": [], "episodes": [], "turns": [], "semantic": False, "ms": 0,
                "hint": "Type a name, topic or word — common words like “the” aren't searched."}
    res = {"ok": True, "q": q, "profile": _profile_matches(words, need_all=False)[:12], "episodes": [], "turns": [],
           "semantic": False}
    db = _db()
    if db is not None:
        try:
            tids = [i for i, _ in db.search_turns(q, limit)]
            eids = [i for i, _ in db.search_episodes(q, 10)]
            emb, idx = memory.archive_index()
            if emb is not None and idx is not None and getattr(emb, "ready", False):
                try:
                    qv = emb.encode_one(q, query=True)
                    sem = [i for i, c in idx.search(qv, 10) if c >= 0.62 and i not in tids]
                    tids += sem[: max(0, limit - len(tids))]
                    eidx = memory._archive.get("ep_index")
                    if eidx is not None:
                        eids += [i for i, c in eidx.search(qv, 5) if c >= 0.62 and i not in eids]
                    res["semantic"] = True
                except Exception:
                    log.exception("memory tab: meaning search failed — keyword results only")
            res["turns"] = [_turn_out(r) for r in db.get_turns(tids)]
            res["episodes"] = [{"id": e["id"], "session": e["session_id"], "date": e.get("date") or "",
                                "title": e.get("title") or "", "summary": e.get("summary") or ""}
                               for e in db.episodes_by_ids(eids)]
        except Exception:
            log.exception("memory tab: search %r failed", q)
            res["error"] = "Searching past conversations failed — profile results only. Details are in the log."
    res["ms"] = round((time.perf_counter() - t0) * 1000)
    log.info("memory tab: search %r → %d profile, %d conversation(s), %d exchange(s)%s in %d ms", q,
             len(res["profile"]), len(res["episodes"]), len(res["turns"]), " (+meaning)" if res["semantic"] else "",
             res["ms"])
    return res


# ================================================================= forgetting ===
def _drop_jsonl(session_id: str, keys: set) -> int:
    """Rewrite one transcript without the lines whose exchange key is in `keys`.
    → lines removed. An emptied transcript of a finished conversation is deleted."""
    from .memdb import turn_key
    if not _SID.fullmatch(session_id or "") or not keys:
        return 0
    path = memory._paths()["conversations"] / f"{session_id}.jsonl"
    if not path.exists():
        return 0
    with memory._lock:                        # log_turn appends under the same lock
        raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
        kept, gone = [], 0
        for line in raw:
            try:
                rec = json.loads(line)
                k = turn_key(session_id, rec.get("t", ""), (rec.get("user") or "").strip(),
                             (rec.get("assistant") or "").strip())
            except Exception:
                kept.append(line)
                continue
            if k in keys:
                gone += 1
            else:
                kept.append(line)
        if not gone:
            return 0
        if not [l for l in kept if l.strip()] and session_id != memory.current_session():
            path.unlink()
            return gone
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        for attempt in range(8):               # Windows: a reader may hold it for a moment
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.05 * (attempt + 1))
    return gone


def _index_remove(kind: str, ids: Iterable[int]) -> None:
    ids = [int(i) for i in ids]
    if not ids:
        return
    idx = memory._archive.get("index" if kind == "turn" else "ep_index")
    if idx is not None:
        try:
            idx.remove(ids)
        except Exception:
            log.exception("vectors: could not drop %s ids from the RAM index", kind)


def forget_turns(ids: Sequence[int], why: str = "memory tab") -> dict:
    """Forget these exchanges everywhere (db + jsonl + profile lines they taught
    or saved + their finished conversation's episode, rebuilt later)."""
    db = _db()
    if db is None:
        return _fail("The memory database isn't open, so nothing could be forgotten.")
    try:
        rows = db.get_turns([int(i) for i in ids])
        if not rows:
            return {"ok": True, "turns": 0, "profile": [], "episodes": 0, "sessions": 0}
        cites = db.profile_lines_citing([r["id"] for r in rows])
        for r in rows:
            db.forget_turn(r["id"])
        _index_remove("turn", [r["id"] for r in rows])
        by_sid: Dict[str, set] = {}
        for r in rows:
            by_sid.setdefault(r["session_id"], set()).add(r["key"])
        jl = 0
        for sid, keys in by_sid.items():
            try:
                jl += _drop_jsonl(sid, keys)
            except Exception:
                log.exception("forget: could not rewrite %s.jsonl — the db copy is gone, the transcript line is not", sid)
        removed = []
        for c in cites:
            got = remove_profile_text(c["line"], f"forgot {why}")
            if got:
                removed.append(got["text"])
        for r in rows:                          # "remember that …" saved a line without evidence
            fact = memtext.extract(r.get("user") or "")
            if fact:
                got = remove_profile_text(fact, f"forgot {why}")
                if got:
                    removed.append(got["text"])
        eps = sessions_gone = 0
        cur = memory.current_session()
        for sid in by_sid:
            if sid == cur:
                continue
            if db.session_turn_count(sid) == 0:
                db.forget_session(sid)
                sessions_gone += 1
                continue
            eid = db.drop_episode(sid)
            if eid is not None:
                _index_remove("episode", [eid])
                eps += 1
        if eps or sessions_gone:
            memory.episodes_changed()
        log.info("forget (%s): %d exchange(s) from %d conversation(s); %d transcript line(s); %d profile line(s)%s; "
                 "%d episode(s) to rebuild; %d conversation(s) emptied", why, len(rows), len(by_sid), jl, len(removed),
                 f" {removed}" if removed else "", eps, sessions_gone)
        return {"ok": True, "turns": len(rows), "profile": removed, "episodes": eps, "sessions": sessions_gone,
                "keys": [r["key"] for r in rows]}
    except Exception:
        log.exception("forget (%s) failed for ids %s", why, list(ids)[:20])
        return _fail("Forgetting failed partway. Details are in the log — try again.")


def forget_last(session_id: Optional[str] = None) -> dict:
    """Voice "forget that": the newest spoken exchange of this conversation."""
    db = _db()
    sid = session_id or memory.current_session()
    if db is None:
        return _fail("my memory store isn't open")
    try:
        row = db.last_turn(sid)
    except Exception:
        log.exception("forget that: lookup failed")
        return _fail("I couldn't reach my memory store")
    if not row:
        return {"ok": True, "turns": 0, "nothing": True}
    res = forget_turns([row["id"]], "forget that")
    if res.get("ok"):
        res.update(user=row.get("user") or "", assistant=row.get("assistant") or "")
    return res


def preview_about(about: str) -> dict:
    """What "forget everything about X" would remove — counts + a few samples."""
    from . import memdb
    words = memdb.about_words(about)
    if not words:
        return _fail("Tell me a name or topic — common words alone can't be forgotten.")
    out = {"ok": True, "about": (about or "").strip()[:120], "words": words, "turns": 0, "sessions": 0,
           "episodes": 0, "profile": [], "sample": []}
    out["profile"] = [p["text"] for p in _profile_matches(words, need_all=True)]
    db = _db()
    if db is not None:
        try:
            tids = db.turns_about(about)
            eids = db.episodes_about(about)
            rows = db.get_turns(tids)
            out.update(turns=len(rows), sessions=len({r["session_id"] for r in rows}), episodes=len(eids),
                       turn_ids=tids, episode_ids=eids)
            out["sample"] = [{"ts": r.get("ts") or "", "user": r.get("user") or "", "assistant": r.get("assistant") or ""}
                             for r in sorted(rows, key=lambda r: r.get("ts") or "", reverse=True)[:4]]
        except Exception:
            log.exception("forget preview %r failed", about)
            return _fail("Searching memory failed. Details are in the log.")
    out["total"] = out["turns"] + out["episodes"] + len(out["profile"])
    log.info("forget preview %r (%s): %d exchange(s) in %d conversation(s), %d episode(s), %d profile line(s)",
             about, " ".join(words), out["turns"], out["sessions"], out["episodes"], len(out["profile"]))
    return out


def forget_about(about: str) -> dict:
    """Forget every exchange, conversation summary and profile line about X."""
    pv = preview_about(about)
    if not pv.get("ok"):
        return pv
    db = _db()
    res = {"ok": True, "about": pv["about"], "turns": 0, "episodes": 0, "sessions": 0, "profile": []}
    if db is not None and pv.get("turn_ids"):
        r = forget_turns(pv["turn_ids"], f"about {pv['about']!r}")
        if not r.get("ok"):
            return r
        res.update(turns=r["turns"], sessions=r["sessions"], profile=list(r["profile"]))
        res["episodes"] += r["episodes"]
    if db is not None and pv.get("episode_ids"):   # summaries that mention X but whose exchanges didn't match
        cur = memory.current_session()
        try:
            for e in db.episodes_by_ids(pv["episode_ids"]):
                if e["session_id"] != cur and db.drop_episode(e["session_id"]) is not None:
                    _index_remove("episode", [e["id"]])
                    res["episodes"] += 1
            memory.episodes_changed()
        except Exception:
            log.exception("forget about %r: episodes", about)
    for text in pv["profile"]:
        got = remove_profile_text(text, f"forgot about {pv['about']!r}")
        if got and got["text"] not in res["profile"]:
            res["profile"].append(got["text"])
    log.info("forget about %r done: %d exchange(s), %d episode(s) dropped for rebuild, %d profile line(s)",
             pv["about"], res["turns"], res["episodes"], len(res["profile"]))
    return res


def forget_session(session_id: str) -> dict:
    name = f"{session_id}.jsonl"
    if not _SID.fullmatch(session_id or ""):
        return _fail("That isn't a conversation name.")
    if session_id == memory.current_session():
        return _fail("This is the conversation happening now — it can't be deleted while it's being written.")
    if memlegacy.delete_chat(name):
        memory.episodes_changed()
        return {"ok": True, "session": session_id}
    db = _db()                                   # transcript already gone → still drop the db side
    if db is not None and db.session_info(session_id):
        try:
            n = db.forget_session(session_id)
            memory.episodes_changed()
            log.info("memory tab: forgot %s from the archive (%d exchange(s), no transcript file)", session_id, n)
            return {"ok": True, "session": session_id}
        except Exception:
            log.exception("memory tab: forget_session %s", session_id)
    return _fail("That conversation couldn't be deleted. Details are in the log.")


def stats() -> dict:
    db = _db()
    prof = memory._profile()
    out = {"profile": prof.count(), "archive": db is not None}
    if db is not None:
        try:
            out.update(db.counts())
        except Exception:
            log.exception("memory tab: counts")
        try:                     # D4 step 3: conversations still waiting for a summary (Memory › "Building memory")
            cur = memory.current_session()
            out["pending"] = len(db.sessions_needing_episode(exclude=[cur]))
            out["summarizable"] = db.sessions_with_turns(exclude=[cur])
        except Exception:
            log.exception("memory tab: pending episodes")
        from . import episodes
        out["worker"] = episodes.status()
    emb, idx = memory.archive_index()
    out["semantic"] = bool(emb is not None and getattr(emb, "ready", False))
    return out


# ============================================================== voice intents ===
# Matched on the transcript, never the LLM. Kept short and anchored so ordinary
# sentences that merely contain "forget" or "wrong" still reach the model.
_PRE = r"^\s*(?:(?:hey\s+)?(?:ora|aura)[,.!]?\s+)?(?:(?:ok(?:ay)?|no|actually|wait)[,.!]?\s+)?(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
FORGET_THAT = re.compile(
    _PRE + r"(?:forget|delete|erase|scratch|don'?t\s+remember|do\s+not\s+remember)\s+"
    r"(?:that|this|what\s+i\s+(?:just\s+)?(?:said|told\s+you)|the\s+last\s+(?:thing|exchange|one|bit|part)(?:\s+(?:i\s+said|we\s+said))?)"
    r"(?:\s+(?:please|ok(?:ay)?|now|too))*\s*[.!?]*\s*$", re.I)
FORGET_ABOUT = re.compile(
    _PRE + r"(?:forget|delete|erase|wipe|remove)\s+(?:everything|anything|all|all\s+of\s+it|whatever\s+you\s+know|"
    r"what\s+you\s+know|all\s+(?:you\s+know|your\s+memories|memories))\s+(?:you\s+know\s+)?(?:about|on|regarding|of)\s+"
    r"(?P<about>.+?)\s*[.!?]*\s*$", re.I)
THATS_WRONG = re.compile(
    r"^\s*(?:no[,.!]?\s+|nope[,.!]?\s+|actually[,.!]?\s+)?"
    r"(?:(?:that's|that\s+is|thats|that\s+was|that's\s+not|you're|you\s+are|you\s+got\s+(?:that|it))\s+)?"
    r"(?:wrong|not\s+(?:right|true|correct|accurate)|incorrect|not\s+me)"
    r"(?:\s+about\s+me)?(?:\s+(?:though|anymore|any\s+more))?\s*[.!]*\s*$", re.I)
# A10.5 real run: "The conversation about Russian plague, I want you to forget that." reached the 8B,
# which answered "Consider it deleted." — nothing was. These catch the other ways he says it.
_VERB = r"(?:forget|erase|delete|wipe|remove|scrub|get\s+rid\s+of)"
_ASK = r"(?:(?:i\s+(?:want|need)\s+you\s+to|i'd\s+like\s+you\s+to|please|can\s+you|could\s+you|would\s+you|go\s+ahead\s+and)\s+)?"
_TALK = (r"(?:conversations?|talks?|chats?|discussions?|stuff|things|everything|anything|all|"
         r"(?:what|everything|anything|all)\s+(?:we|i|you)\s+(?:said|talked|discussed|told\s+you|know|remember))")
FORGET_ABOUT2 = re.compile(
    _PRE + _ASK + _VERB + r"\s+(?:(?:the|our|that|those|all\s+(?:the|our)?|every)\s+)?" + _TALK +
    r"\s+(?:we\s+had\s+|you\s+have\s+|you\s+know\s+)?(?:(?:about\s+)?(?:regarding|concerning)|about|on|of|with)\s+(?P<about>[^,.!?]+?)\s*[.!?]*\s*$", re.I)
FORGET_LEAD = re.compile(
    r"^\s*(?:(?:the|our|that)\s+)?(?:conversations?|talks?|chats?|discussions?|stuff|part)\s+(?:about|on|regarding|with)\s+"
    r"(?P<about>[^,.!?]+?)\s*[,.;:—-]*\s*" + _ASK + _VERB + r"\s+(?:that|it|this|them|all\s+of\s+it|it\s+all)"
    r"(?:\s+(?:please|now|too))*\s*[.!?]*\s*$", re.I)
FORGET_BARE = re.compile(_PRE + _ASK + r"(?:forget|erase|delete|wipe)\s+(?:all\s+)?about\s+(?P<about>[^,.!?]+?)\s*[.!?]*\s*$", re.I)
_NOT_SUBJECT = re.compile(r"^(?:it|that|this|them|me|him|her|you|everything|anything|nothing)$", re.I)
FORGET_WORD = re.compile(r"\b(?:forget|forgot|erase|delete|wipe|scrub)\b", re.I)


def parse_forget(text: str) -> Optional[tuple]:
    """("that", None) = the last exchange · ("about", subject) · None = not a forget request."""
    t = (text or "").strip()
    if not t or len(t.split()) > 18:
        return None
    if FORGET_THAT.match(t):
        return ("that", None)
    for rx in (FORGET_ABOUT, FORGET_ABOUT2, FORGET_LEAD):
        m = rx.match(t)
        if m:
            a = m.group("about").strip()
            if a and not _NOT_SUBJECT.match(a):
                return ("about", a)
    m = FORGET_BARE.match(t)
    if m:
        a = m.group("about").strip()
        if a and not _NOT_SUBJECT.match(a) and len(a.split()) <= 6:
            return ("about", a)
    return None


NO_FAKE_FORGET = ("You cannot delete, erase or forget anything yourself, so never say that you did. If Grant wants "
                  "something forgotten, tell him to say \"forget everything about\" and the topic, or \"forget that\" "
                  "right after the exchange.")


_YES = re.compile(r"^\s*(?:yes|yeah|yep|yup|ya|sure|do\s+it|go\s+ahead|confirm(?:ed)?|forget\s+(?:it|them|all)|"
                  r"delete\s+(?:it|them)|please\s+do|absolutely|correct|ok(?:ay)?|affirmative|i'm\s+sure|definitely)\b", re.I)
_NO = re.compile(r"^\s*(?:no|nope|nah|don't|do\s+not|cancel|never\s*mind|keep\s+(?:it|them)|stop|wait|hold\s+on|not\s+now)\b", re.I)
_FIRST = re.compile(r"\b(?:first|1st|former|top)\b", re.I)
_SECOND = re.compile(r"\b(?:second|2nd|latter|other|last)\b", re.I)
_ONE, _TWO = re.compile(r"^\s*(?:the\s+)?(?:number\s+)?one\b", re.I), re.compile(r"\b(?:number\s+)?two\b", re.I)
_BOTH = re.compile(r"\b(?:both|all|either|each)\b", re.I)
_NEITHER = re.compile(r"^\s*(?:neither|none|never\s*mind|nothing|no(?:pe)?|nah|cancel|keep\s+(?:them|both))\b", re.I)


def yes_no(text: str) -> Optional[str]:
    """'yes' / 'no' / None (not a clear answer — the line goes on as ordinary speech)."""
    t = (text or "").strip()
    if not t or len(t.split()) > 8:
        return None
    if _NO.match(t):
        return "no"
    if _YES.match(t):
        return "yes"
    return None


def pick(text: str, n: int) -> Optional[List[int]]:
    """Which of n read-out lines Grant means. [] = none; None = unclear."""
    t = (text or "").strip()
    if not t or len(t.split()) > 10:
        return None
    if _NEITHER.match(t):
        return []
    if _BOTH.search(t):
        return list(range(n))
    a, b = bool(_FIRST.search(t)), bool(_SECOND.search(t))
    if not a and not b:
        a, b = bool(_ONE.search(t)), bool(_TWO.search(t))
    if a and not b:
        return [0]
    if b and not a:
        return [n - 1]
    return None


def mentions(text: str, words: Sequence[str]) -> bool:
    """True when `text` carries every word of a "forget everything about" subject."""
    return bool(words) and all(_word_rx(w).search(text or "") for w in words)


def about_phrase(about: str) -> str:
    """Spoken form of the subject, from ORA's side: "my brother" → "your brother"."""
    a = re.sub(r"[.!?]+$", "", (about or "").strip())
    return memtext._swap_person(a) if a else a


def _n(k: int, one: str, many: str) -> str:
    return f"{k} {one if k == 1 else many}"


def preview_line(pv: dict) -> str:
    """What ORA says before forgetting everything about X (it asks once)."""
    about = about_phrase(pv.get("about", ""))
    parts = []
    if pv.get("turns"):
        parts.append(_n(pv["turns"], "exchange", "exchanges")
                     + (f" across {_n(pv['sessions'], 'conversation', 'conversations')}" if pv.get("sessions", 0) > 1 else ""))
    if pv.get("episodes"):
        parts.append(_n(pv["episodes"], "conversation summary", "conversation summaries"))
    if pv.get("profile"):
        parts.append(_n(len(pv["profile"]), "line in your profile", "lines in your profile"))
    if not parts:
        return f"I don't have anything about {about}."
    what = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"I found {what} about {about}. Forget all of it?"


def done_line(res: dict) -> str:
    about = about_phrase(res.get("about", ""))
    if not res.get("ok"):
        return "I couldn't forget that — something went wrong. It's in the log."
    return f"Done. Everything about {about} is forgotten."
