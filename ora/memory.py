"""
Long-term memory (A10). Plain files Grant can open in notepad, plus one SQLite
archive that makes them searchable:

    memory/
      profile.md          who Grant is + how to talk to him — the source of
                          truth (ora/profile.py); "remember …", learned lines
                          and measured interaction patterns all land here
      ora.db              every exchange, episodes, profile history (memdb.py)
      conversations/      full transcript of every session (one jsonl per run)
      _pre_a10/           facts.md / personality.md / summary.md from before
                          A10.2, folded into profile.md on first boot

How it reaches the model: the system prompt is config.SYSTEM_PROMPT + the
profile CORE + the last few episodes, recomposed only when one of those
changes, so LM Studio's prompt cache holds. Everything else — any past
exchange, any episode, the non-core profile sections — arrives per turn
through recall (ora/recall.py, A10.3): a few dated snippets prepended to
Grant's latest message only. Until recall's vectors are ready (or with Recall
off) the non-core sections ride in the prompt, capped. The last few
exchanges of the previous session are seeded into the live history.

The spoken keyword is "remember" — detected on the transcript BEFORE the LLM
sees it, written straight to profile.md, confirmed through TTS with no LLM
round-trip, so a save can never be lost to a model that ignores instructions.

Nothing in here is allowed to raise into the voice loop — a memory problem
must never take a turn down.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

from . import clock, config, memgate, profile, recall

from .memtext import _swap_person, classify

log = logging.getLogger("ora.memory")

HERE = Path(__file__).resolve().parent.parent


def _root() -> Path:
    custom = getattr(config, "MEMORY_DIR", "") or ""
    return Path(custom) if custom else HERE / "memory"


_lock = threading.Lock()
_run_stamp = time.strftime("%Y%m%d-%H%M%S")


def _paths() -> dict:
    root = _root()
    return {
        "root": root,
        "facts": root / "facts.md",
        "personality": root / "personality.md",
        "profile": root / "profile.md",
        "conversations": root / "conversations",
        "current": root / "conversations" / f"chat-{_run_stamp}.jsonl",
    }


def ensure_dirs() -> None:
    try:
        p = _paths()
        p["conversations"].mkdir(parents=True, exist_ok=True)
        if not p["profile"].exists():
            with _lock:
                if profile.migrate(p["root"]) is None:
                    profile.ensure(p["profile"])
    except Exception:
        log.exception("could not create memory folder")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return ""


def recall_line(max_items: int = 8) -> str:
    """Spoken read-back of what is actually in profile.md (newest first)."""
    ensure_dirs()
    prof = profile.load(_paths()["profile"])
    items = [l for s, l in prof.all() if not l.source.startswith("measured")]
    if not items:
        return "My memory's empty. Say \"remember\" and then the thing, and I'll save it."
    items.sort(key=lambda l: l.date or "0000")
    shown = items[-max_items:]
    more = f" Plus {len(items) - len(shown)} more in the Memory tab." if len(items) > len(shown) else ""
    return f"I've got {len(items)} saved. " + ". ".join(_swap_person(l.text).rstrip(".") for l in shown) + "." + more


def remember(content: str) -> Tuple[str, str]:
    """Store `content` in profile.md. Returns (kind, stored_line) — kind is
    'personality' (→ How to talk to me) or 'fact' (→ its best-fit section)."""
    ensure_dirs()
    kind = classify(content)
    section = profile.TALK if kind == "personality" else profile.best_section(content)
    added, where = profile.add(_paths()["profile"], section, content, "you said")
    _profile_log(where, content, "you said", "add" if added else "repeat")
    log.info("remembered (%s → %s%s): %s", kind, where, "" if added else ", already there", content[:80])
    return kind, content


def profile_path() -> Path:
    return _paths()["profile"]


def counts() -> dict:
    prof = _profile()
    talk = len(prof.lines(profile.TALK))
    return {
        "facts": prof.count() - talk,
        "personality": talk,
        "has_summary": _episode_count() > 0,
        "archive": _archive_count(),
    }


def _profile() -> "profile.Profile":
    try:
        ensure_dirs()
        return profile.load(_paths()["profile"])
    except Exception:
        log.exception("profile.md unreadable")
        return profile.Profile()


def _profile_log(section: str, line: str, source: str, action: str, evidence: Optional[int] = None) -> None:
    db = _archive["db"]
    if db is None:
        return
    try:
        db.log_profile(section, line, source, action, evidence)
    except Exception:
        log.exception("archive: profile_log write failed")


def _episode_count() -> int:
    db = _archive["db"]
    if db is None:
        return 0
    try:
        return db.counts()["episodes"]
    except Exception:
        return 0


def _archive_count() -> Optional[int]:
    db = _archive["db"]
    if db is None:
        return None
    try:
        with db._lock:
            return db.conn.execute("SELECT count(*) FROM turns").fetchone()[0]
    except Exception:
        return None


# ========================================================== system prompt ====
_prompt_cache: dict = {"key": None, "text": ""}


_episodes_ver = [0]


def episodes_changed() -> None:
    """An episode was written — the prompt's recent-conversations block is stale."""
    _episodes_ver[0] += 1


def current_session() -> str:
    return _paths()["current"].stem


def _mtimes() -> tuple:
    try:
        return (_paths()["profile"].stat().st_mtime_ns,)
    except Exception:
        return (0,)


def recent_episodes_text(n: int = 3, cap: int = 900) -> str:
    """Last `n` finished sessions as dated one-liners (the live one is already in the history)."""
    db = _archive["db"]
    if db is None or n <= 0:
        return ""
    try:
        eps = db.recent_episodes(n, exclude=[current_session()])
    except Exception:
        log.exception("archive: recent episodes")
        return ""
    out, used = [], 0
    for e in eps:
        title = "" if memgate.touches(e["title"]) else e["title"]          # A14: gated topics stay out
        ago = clock.days_ago(e["date"])                                   # A16: the 9B can't count days itself
        line = f"- {e['date']}{f' ({ago})' if ago else ''} · {title or 'conversation'} — {memgate.strip_text(e['summary'])}"
        threads = [t for t in (e.get("open_threads") or "").splitlines() if t.strip() and not memgate.touches(t)]
        if threads:
            line += " Still open: " + "; ".join(threads) + "."
        if used + len(line) > cap:
            line = line[:max(0, cap - used - 1)].rstrip() + "…"
        if len(line) > 20:
            out.append(line)
            used += len(line) + 1
        if used >= cap:
            break
    return "\n".join(out)


# A16 C3/C4 (2026-10-13 run): the 9B invented "born in Sampleville as you were", "we spoke five days ago on
# Thursday", and drifted into "Check yer phone, genius." / "Aye, good." at temperature 0.95.
FACT_RULES = ("Facts about his family, birthdays, ages, places and when you last talked: say only what your memory "
              "above or this conversation states. If it isn't there, say you don't know or ask him — never fill in a "
              "place, a date, a relation or how long ago something was. When he corrects you, his version is the "
              "fact from then on.")
PLAIN_RULES = ("Sound like a real person talking: natural contractions are fine. "
               "Keep it short and curious — usually one or two sentences, with one real "
               "question when it helps you understand him. An occasional Hmm... or Yeah... "
               "is fine for a thought pause. Do not put on a fake dialect or accent spelling "
               "(yer, aye, pirate talk), and do not insult him — wit and light sarcasm are "
               "fine when they fit.")

_texts = {"key": None, "lines": []}


def profile_texts() -> list:
    """Every profile line he hasn't gated (A16 clock note) — re-read only when profile.md changes."""
    if not getattr(config, "MEMORY_ENABLED", True):
        return []
    key = _mtimes()
    if _texts["key"] != key:
        _texts["lines"] = [l.text for _, l in _profile().all() if l.text and not memgate.touches(l.text)]
        _texts["key"] = key
    return _texts["lines"]


def compose_system_prompt() -> str:
    """config.SYSTEM_PROMPT (live, Tune-panel editable) + profile CORE (+ the
    other sections, capped, until A10.3 recall) + recent episodes.

    Recomposed only when profile.md changes (mtime), an episode is written, or
    the base prompt / caps change — a normal turn costs one stat()."""
    base = config.SYSTEM_PROMPT
    if not getattr(config, "MEMORY_ENABLED", True):
        return base
    core_cap = int(getattr(config, "PROFILE_CORE_CHARS", 4800))
    covered = recall_covers_profile()                                   # A10.3: recall brings the rest per turn
    extra_cap = 0 if covered else int(getattr(config, "MEMORY_MAX_PROMPT_CHARS", 1500))   # Tune › Memory; advisor trims it
    n_eps = int(getattr(config, "EPISODES_IN_PROMPT", 3))
    key = (base, _mtimes(), _episodes_ver[0], _archive["db"] is not None, core_cap, extra_cap, n_eps, covered,
           time.strftime("%Y-%m-%d"))                                  # A16: "(3 days ago)" moves at midnight
    if _prompt_cache["key"] == key:
        return _prompt_cache["text"]

    prof = _profile()
    parts = [base]
    core = memgate.strip_lines(profile.core_text(prof, core_cap))        # A14: gated topics come only via recall,
    extra = memgate.strip_lines(profile.extra_text(prof, extra_cap))     # and only when he raises them
    if core or extra:
        parts.append(
            "What you know about the user — from his own words and from measuring how he talks to you. "
            "Treat every line as true and current unless he corrects it, and follow every line under "
            "'How to talk to me' (later lines win over earlier ones):\n" + "\n".join(x for x in (core, extra) if x))
    eps = recent_episodes_text(n_eps)
    if eps:
        parts.append("Your most recent earlier conversations with him (newest first):\n" + eps)
    parts.append(
        "Your memory above is real and persists between conversations. When an answer uses it, say so briefly "
        "(\"You told me...\", \"Last time we...\"). If something is not in your memory, say you don't remember "
        "it — never invent a past conversation, a date or a detail. Saving is automatic when the user says "
        "\"remember ...\"; never say you'll remember something the system didn't save - if they want something "
        "kept, tell them to say \"remember\" and the thing."
    )
    parts.append(FACT_RULES)
    if getattr(config, "TALK_PLAIN", True):
        parts.append(PLAIN_RULES)
    text = "\n\n".join(parts)
    _prompt_cache["key"], _prompt_cache["text"] = key, text
    log.info("memory loaded into the prompt: profile %d line(s) (core %d chars, extra %d%s), %d episode(s) — %d chars total",
             prof.count(), len(core), len(extra), ", the rest via recall" if covered else "",
             len(eps.splitlines()) if eps else 0, len(text))
    return text


# =========================================================== conversation ====
def log_turn(user: str, assistant: str, mode: str = "", *, route: Optional[str] = None,
             barged_in: Optional[bool] = None, first_audio_ms: Optional[float] = None,
             question: Optional[str] = None) -> None:
    """Append one exchange to this session's transcript. mode="work" (A11): a
    work-mode exchange — archived, never seeded back into the voice history.
    A10: also written to ora.db (route/barge-in/first-audio kept; a work turn's
    route is "work") and queued for a vector. The jsonl line is written first."""
    t = time.strftime("%H:%M:%S")
    if mode == "work":
        route = "work"
    source = "interview" if mode == "interview" else "live"     # A10.2b: kept out of the L5 stats + voice seed
    meta = {k: v for k, v in (("route", route), ("barged_in", barged_in),
                              ("first_audio_ms", None if first_audio_ms is None else round(first_audio_ms)))
            if v is not None}
    try:
        ensure_dirs()
        rec = {"t": t, "user": user, "assistant": assistant, **meta}
        if mode:
            rec["mode"] = mode
        if source != "live":
            rec["source"] = source
        if question:
            rec["q"] = question
        with _lock:
            with open(_paths()["current"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        log.exception("could not log the turn")
    _archive_turn(t, user, assistant, meta, source)


# ============================================================ A10 archive ====
# memory/ora.db — see ora/memdb.py. Opened off the voice loop at boot
# (start_archive, in an executor), closed at shutdown (stop_archive). A
# daemon worker loads the embedder, fills vectors for every archived turn,
# then embeds each new turn as it is logged.
_archive: dict = {"db": None, "embedder": None, "index": None, "ep_index": None, "thread": None,
                  "queue": queue.Queue(), "stop": threading.Event(), "model": None}


def archive_db():
    return _archive["db"]


def archive_index():
    """(embedder, VectorIndex) once vectors are ready, else (None, None)."""
    return _archive["embedder"], _archive["index"]


def start_archive() -> dict:
    """Open ora.db, bring every transcript into it (idempotent), start the
    vector worker. Blocking — run it in an executor."""
    if not getattr(config, "ARCHIVE_ENABLED", True) or _archive["db"] is not None:
        return {}
    from . import memdb
    try:
        ensure_dirs()
        t0 = time.perf_counter()
        p = _paths()
        db = memdb.MemDB(p["root"] / "ora.db")
        db.ensure_session(p["current"].stem)
        imp = db.import_conversations(p["conversations"])
        c = db.counts()
        _archive["db"] = db
        log.info("archive: %d session(s), %d exchange(s) (%s → %s); import read %d file(s), added %d, %.0f ms",
                 c["sessions"], c["turns"], (c["first"] or "-")[:10], (c["last"] or "-")[:10],
                 imp["read"], imp["added"], (time.perf_counter() - t0) * 1000)
    except Exception:
        log.exception("archive: could not open memory/ora.db — conversations still go to the jsonl files")
        return {}
    _archive["stop"].clear()
    th = threading.Thread(target=_vector_worker, name="ora-vectors", daemon=True)
    _archive["thread"] = th
    th.start()
    return c


def stop_archive() -> None:
    db = _archive["db"]
    if db is None:
        return
    _archive["stop"].set()
    th = _archive["thread"]
    if th is not None:
        th.join(timeout=3.0)
    try:
        p = _paths()
        db.import_jsonl(p["current"])          # anything logged before the archive opened
        db.end_session(p["current"].stem)
        db.close()
        log.info("archive: closed")
    except Exception:
        log.exception("archive: close failed")
    _archive.update(db=None, thread=None, index=None, ep_index=None, embedder=None)


def _archive_turn(t: str, user: str, assistant: str, meta: dict, source: str = "live") -> None:
    db = _archive["db"]
    if db is None:
        return
    try:
        from .memdb import now_iso
        tid = db.add_turn(_paths()["current"].stem, t, user, assistant, ts=now_iso(), source=source, **meta)
        if tid is not None:
            _archive["queue"].put(tid)
    except Exception:
        log.exception("archive: could not store the turn (the jsonl line is safe)")


def _vector_worker() -> None:
    from .embed import Embedder, VectorIndex, vector_text
    db, stop, q = _archive["db"], _archive["stop"], _archive["queue"]
    emb = Embedder()
    if not emb.load():
        return
    model = emb.model_name
    try:
        n = db.drop_interview_turn_vectors()
        if n:
            log.info("vectors: %d interview answer(s) queued to re-embed with their question", n)
    except Exception:
        log.exception("vectors: interview re-embed")
    try:
        ids, mat = db.load_vectors("turn", model)
        idx = VectorIndex(ids, mat)
        _archive.update(embedder=emb, index=idx, model=model)
        t0, n = time.perf_counter(), 0
        batch = int(getattr(config, "EMBED_BATCH", 32))
        while not stop.is_set():
            rows = db.turns_missing_vectors(model, batch)
            if not rows:
                break
            vecs = emb.encode([vector_text(r) for r in rows], batch=batch)
            db.put_vectors("turn", model, zip((r["id"] for r in rows), vecs))
            idx.add([r["id"] for r in rows], vecs)
            n += len(rows)
            stop.wait(0.02)                      # let the voice loop breathe between batches
        log.info("vectors: %d new in %.0f ms; index holds %d exchange(s) (%s, %s)",
                 n, (time.perf_counter() - t0) * 1000, len(idx), model, emb.device)
    except Exception:
        log.exception("vectors: backfill failed — keyword search still works")
        return
    try:
        eids, emat = db.load_vectors("episode", model)
        _archive["ep_index"] = VectorIndex(eids, emat)
    except Exception:
        log.exception("vectors: episode index")
    try:                                           # A10.3: first recall must not pay kernel warm-up
        t0 = time.perf_counter()
        emb.encode_one("warm up the query path", query=True)
        log.info("recall: query path warm in %.0f ms", (time.perf_counter() - t0) * 1000)
    except Exception:
        log.exception("recall: warm-up failed")
    next_ep = 0.0
    while not stop.is_set():
        if time.monotonic() >= next_ep:            # A10.2: episodes written since the last look
            next_ep = time.monotonic() + 10.0
            _embed_episodes(emb, db, model)
            _refresh_profile_index(emb)
        try:
            tid = q.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            rows = db.get_turns([tid])
            if rows:
                t0 = time.perf_counter()
                r0 = rows[0]
                prev = None
                if r0.get("source") == "interview":
                    p0 = db.prev_turn(tid)
                    prev = p0 and p0.get("assistant")
                v = emb.encode([vector_text(r0, prev)])
                db.put_vectors("turn", model, [(tid, v[0])])
                idx.add([tid], v)
                log.debug("vectors: turn %d embedded in %.0f ms", tid, (time.perf_counter() - t0) * 1000)
        except Exception:
            log.exception("vectors: could not embed turn %s", tid)


# ============================================================ A10.3 recall ====
_pindex = recall.ProfileIndex()
_pitems: dict = {"key": None, "items": []}


def _profile_items() -> list:
    """Non-core profile lines as (section, text, date) — re-read only when profile.md changes."""
    key = _mtimes()
    if _pitems["key"] != key:
        prof = _profile()
        _pitems["items"] = [(s, l.text, l.date) for s, l in prof.all()          # A14: gated CORE lines are recall-only
                            if l.text and (s not in profile.CORE or memgate.touches(l.text))]
        _pitems["key"] = key
    return _pitems["items"]


def _refresh_profile_index(emb) -> None:
    try:
        t0 = time.perf_counter()
        if _pindex.update(_profile_items(), emb):
            log.info("recall: %d profile line(s) indexed in %.0f ms", len(_pindex.items), (time.perf_counter() - t0) * 1000)
    except Exception:
        log.exception("recall: profile index")


def recall_covers_profile() -> bool:
    """True once recall can bring the non-core profile sections itself (so the
    prompt can drop them): Recall on, archive open, embedder up, lines embedded."""
    emb = _archive["embedder"]
    return bool(getattr(config, "RECALL_ENABLED", True) and _archive["db"] is not None
                and emb is not None and getattr(emb, "ready", False) and _pindex.key is not None and _pindex.embedded)


def recall_for_turn(text: str, *, exclude_texts=(), state: Optional[dict] = None, turn_no: int = 0) -> "recall.Result":
    """Blocking (session runs it in a thread with a hard timeout)."""
    db = _archive["db"]
    if db is None:
        return recall.Result(skipped="archive not open")
    emb = _archive["embedder"]
    try:
        _pindex.update(_profile_items())          # lexical refresh only; vectors come from the worker
    except Exception:
        log.exception("recall: profile lines")
    return recall.recall(text, db=db, embedder=emb, turn_index=_archive["index"], ep_index=_archive["ep_index"],
                         profile_index=_pindex, exclude_session=current_session(), exclude_texts=exclude_texts,
                         state=state, turn_no=turn_no)


def greeting_thread() -> Optional[str]:
    """A10.3 proactive opener: one open thread from the latest finished
    conversation (< 7 days old), said once — never the same thread twice."""
    db = _archive["db"]
    if db is None or not getattr(config, "PROACTIVE_CALLBACKS", True):
        return None
    try:
        import datetime as _dt
        eps = db.recent_episodes(1, exclude=[current_session()])
        if not eps:
            return None
        e = eps[0]
        age = (_dt.date.today() - _dt.date.fromisoformat(e["date"][:10])).days
        threads = [t.strip(" -•.") for t in (e.get("open_threads") or "").splitlines()
                   if t.strip(" -•.") and not memgate.touches(t)]                          # A14
        if age > int(getattr(config, "GREETING_THREAD_DAYS", 7)) or not threads:
            return None
        thread = threads[0][:120]
        key = f"{e['id']}:{thread}"
        if db.kv_get("greeting_thread") == key:
            return None
        db.kv_set("greeting_thread", key)
        when = "Yesterday" if age == 1 else "Earlier today" if age == 0 else f"{age} days ago"
        log.info("recall: greeting brings up an open thread from %s (%s): %r", e["date"], e["title"][:60], thread)
        return f"{when} we left something open: {thread}."            # A14: no closing question
    except Exception:
        log.exception("recall: greeting thread")
        return None


def episode_text(e: dict) -> str:
    return f"{e.get('title', '')}. {e.get('summary', '')} Topics: {', '.join((e.get('topics') or '').splitlines())}"


def _embed_episodes(emb, db, model: str) -> int:
    idx = _archive["ep_index"]
    if idx is None:
        return 0
    try:
        rows = db.episodes_missing_vectors(model, 32)
        if not rows:
            return 0
        vecs = emb.encode([episode_text(r) for r in rows])
        db.put_vectors("episode", model, zip((r["id"] for r in rows), vecs))
        idx.remove([r["id"] for r in rows])            # a rebuilt episode replaces its old vector
        idx.add([r["id"] for r in rows], vecs)
        log.info("vectors: %d episode(s) embedded; episode index holds %d", len(rows), len(idx))
        return len(rows)
    except Exception:
        log.exception("vectors: could not embed episodes")
        return 0


def _conversation_files(include_current: bool = False) -> List[Path]:
    p = _paths()
    try:
        files = sorted(p["conversations"].glob("chat-*.jsonl"))
    except Exception:
        return []
    if not include_current:
        files = [f for f in files if f.name != p["current"].name]
    return files


def seed_history(exchanges: Optional[int] = None) -> List[dict]:
    """The tail of the previous session, as chat messages, so the new session
    starts mid-relationship instead of from zero."""
    if not getattr(config, "MEMORY_ENABLED", True):
        return []
    n = exchanges if exchanges is not None else getattr(config, "MEMORY_SEED_TURNS", 3)
    if n <= 0:
        return []
    files = _conversation_files()
    if not files:
        return []
    out: List[dict] = []
    try:
        recs = []
        for line in _read(files[-1]).splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("mode") not in ("work", "interview"):   # A11 code answers / A10.2b interview: not voice context
                recs.append(rec)
        for rec in recs[-n:]:
            if rec.get("user"):
                out.append({"role": "user", "content": rec["user"]})
            if rec.get("assistant"):
                out.append({"role": "assistant", "content": rec["assistant"]})
    except Exception:
        log.exception("could not seed history")
    return out


# ========================================================= A10.2 profile ====
# Episodes (ora/episodes.py) replace the old rolling summary.md; these are the
# hooks the episode worker calls, off the event loop.
def learn_lines(cands: List[dict], source: str) -> int:
    """Profile lines the episode builder learned — each already grounded in an
    exchange. Applied immediately (A10 Q3). Returns how many were new."""
    path = _paths()["profile"]
    n = 0
    for c in cands:
        try:
            added, where = profile.add(path, c["section"], c["fact"], source)
        except Exception:
            log.exception("profile: could not add a learned line")
            continue
        if added:
            n += 1
            _profile_log(where, c["fact"], source, "add", c.get("turn_id"))
            log.info("profile: learned [%s] %s (turn %s)", where, c["fact"][:100], c.get("turn_id"))
    return n


def update_patterns() -> bool:
    """A10 L5 — recompute the measured Interaction patterns lines."""
    db = _archive["db"]
    if db is None:
        return False
    try:
        lines = profile.interaction_patterns(db.interaction_rows(), int(getattr(config, "PATTERNS_MIN_TURNS", 30)))
        if not lines:
            return False
        changed = profile.set_measured(_paths()["profile"], lines)
        if changed:
            log.info("profile: interaction patterns measured — %s", " | ".join(lines))
        return changed
    except Exception:
        log.exception("profile: interaction patterns failed")
        return False


# ============================================================== management ===
# Everything the Memory panel needs: list, read, edit, delete. Same rules as
# the rest of this module — plain files, never raising into the caller.
# Profile lines are addressed by their index in the list the panel displays.

