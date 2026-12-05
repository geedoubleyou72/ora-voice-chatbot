"""
A10 L1 — the archive. Every exchange ORA has ever had, in one SQLite file
(memory/ora.db, WAL) with full-text search and room for vectors, episodes,
profile history and the first-run interview.

Plain stdlib sqlite3 (FTS5 is compiled into CPython's Windows build). One
connection guarded by an RLock: writes come from the executor thread that
logs turns, the background vector worker and the Memory tab; all are short.

The jsonl transcripts in memory/conversations stay the raw, crash-safe log.
import_conversations() makes the db agree with them (idempotent: every
exchange has a content key, so re-importing never duplicates, and anything
forgotten is tombstoned so it never comes back).

Nothing here may raise into the voice loop — callers in memory.py wrap it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger("ora.memdb")

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,          -- chat-YYYYMMDD-HHMMSS (the jsonl stem)
    started     TEXT NOT NULL,             -- ISO local time
    ended       TEXT,
    turns       INTEGER NOT NULL DEFAULT 0,
    episode_id  INTEGER
);
CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY,
    key             TEXT NOT NULL UNIQUE,  -- content key: session|time|user|assistant
    session_id      TEXT NOT NULL,
    ts              TEXT NOT NULL,         -- ISO local time
    user            TEXT NOT NULL,
    assistant       TEXT NOT NULL,
    route           TEXT,                  -- local | claude | live | NULL (backfilled, unknown)
    barged_in       INTEGER,               -- 1 = Grant talked over the reply
    first_audio_ms  INTEGER,
    source          TEXT NOT NULL DEFAULT 'live'   -- live | backfill | interview
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS turns_ts ON turns(ts);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    user, assistant, content='turns', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, user, assistant) VALUES (new.id, new.user, new.assistant);
END;
CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, user, assistant) VALUES ('delete', old.id, old.user, old.assistant);
END;
CREATE TABLE IF NOT EXISTS episodes (
    id            INTEGER PRIMARY KEY,
    session_id    TEXT NOT NULL UNIQUE,
    date          TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT '',
    summary       TEXT NOT NULL DEFAULT '',
    topics        TEXT NOT NULL DEFAULT '',
    decisions     TEXT NOT NULL DEFAULT '',
    open_threads  TEXT NOT NULL DEFAULT '',
    model         TEXT,
    created       TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    title, summary, topics, content='episodes', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, title, summary, topics) VALUES (new.id, new.title, new.summary, new.topics);
END;
CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, title, summary, topics) VALUES ('delete', old.id, old.title, old.summary, old.topics);
END;
CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, title, summary, topics) VALUES ('delete', old.id, old.title, old.summary, old.topics);
    INSERT INTO episodes_fts(rowid, title, summary, topics) VALUES (new.id, new.title, new.summary, new.topics);
END;
CREATE TABLE IF NOT EXISTS vectors (
    kind    TEXT NOT NULL,                 -- turn | episode | profile
    ref_id  INTEGER NOT NULL,
    model   TEXT NOT NULL,
    dim     INTEGER NOT NULL,
    vec     BLOB NOT NULL,                 -- float32, L2-normalised
    PRIMARY KEY (kind, ref_id, model)
);
CREATE TABLE IF NOT EXISTS profile_log (
    id             INTEGER PRIMARY KEY,
    ts             TEXT NOT NULL,
    section        TEXT NOT NULL,
    line           TEXT NOT NULL,
    source         TEXT NOT NULL,
    action         TEXT NOT NULL,          -- add | correct | forget
    evidence_turn  INTEGER
);
CREATE TABLE IF NOT EXISTS interview (
    qid      TEXT PRIMARY KEY,
    section  TEXT NOT NULL,
    question TEXT NOT NULL,
    answer   TEXT,
    ts       TEXT,
    status   TEXT NOT NULL DEFAULT 'pending'   -- pending | asked | answered | skipped
);
CREATE TABLE IF NOT EXISTS kv (
    key    TEXT PRIMARY KEY,               -- small app state, e.g. interview.completed (A10.2b)
    value  TEXT
);
CREATE TABLE IF NOT EXISTS tombstones (
    kind  TEXT NOT NULL,                   -- turn | session
    ref   TEXT NOT NULL,                   -- turn content key | session id
    ts    TEXT NOT NULL,
    PRIMARY KEY (kind, ref)
);
CREATE TABLE IF NOT EXISTS imported_files (
    name   TEXT PRIMARY KEY,
    size   INTEGER NOT NULL,
    mtime  REAL NOT NULL,
    rows   INTEGER NOT NULL
);
"""

_STEM = re.compile(r"chat-(\d{8})-(\d{6})")


def now_iso() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


def turn_key(session_id: str, t: str, user: str, assistant: str) -> str:
    """Stable identity of one exchange — the same for the live write and a later
    re-import of its jsonl line, so the two never duplicate."""
    h = hashlib.sha1(f"{session_id}\x1f{t}\x1f{user}\x1f{assistant}".encode("utf-8")).hexdigest()
    return h[:20]


def session_start(session_id: str) -> Optional[_dt.datetime]:
    m = _STEM.fullmatch(session_id)
    if not m:
        return None
    try:
        return _dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def turn_ts(session_id: str, t: str, prev: Optional[_dt.datetime] = None) -> str:
    """ISO timestamp for a jsonl line's "HH:MM:SS". Sessions that run past
    midnight roll the date forward (time-of-day goes backwards)."""
    start = session_start(session_id) or _dt.datetime.now()
    try:
        hh, mm, ss = (int(x) for x in (t or "").split(":"))
        cand = start.replace(hour=hh, minute=mm, second=ss)
    except Exception:
        return (prev or start).replace(microsecond=0).isoformat()
    base = prev or start
    while cand < base - _dt.timedelta(minutes=5):      # small skew tolerated; a real wrap is hours
        cand += _dt.timedelta(days=1)
    return cand.isoformat()


def fts_query(text: str) -> str:
    """Grant's words → a safe FTS5 query: each word quoted, OR-joined, stopwords
    dropped so "what did we talk about the truck" searches truck."""
    # O4 #25: split the way FTS5's unicode61 tokenizer does — apostrophes separate words and
    # accented letters are letters. "O'Brien's" was "obriens" (never indexed: the archive has
    # "o" "brien" "s"); "José" lost its é and became "jos".
    words = []
    for whole in re.findall(r"[^\W_]+(?:['’][^\W_]+)*", (text or "").lower()):
        norm = whole.replace("’", "'")
        if norm in _STOP or norm.replace("'", "") in _STOP:      # i'm, it's, that's
            continue
        words.extend(w for w in norm.split("'") if len(w) > 1 and w not in _STOP)
    words = list(dict.fromkeys(words))[:16]
    return " OR ".join(f'"{w}"' for w in words if w)


def about_words(text: str) -> List[str]:
    """A10.4 "forget everything about X": the distinctive words of X, in order
    (stopwords, possessives and articles dropped) — "my brother Mike" → brother, mike."""
    words = []
    for whole in re.findall(r"[^\W_]+(?:['’][^\W_]+)*", (text or "").lower()):
        norm = whole.replace("’", "'")
        if norm in _STOP or norm.replace("'", "") in _STOP:
            continue
        w = norm.split("'")[0]
        if len(w) > 1 and w not in _STOP:
            words.append(w)
    return list(dict.fromkeys(words))[:8]


def about_stem(w: str) -> str:
    """Prefix that catches a word's family: russian ↔ russia, plague ↔ plagues,
    brisket ↔ briskets (A10.5 real run: "Russian plague" missed "plague in Russia").
    Short words stay exact — porter stems them on both sides."""
    return w[:-1] if len(w) >= 6 else w


def about_query(text: str) -> str:
    """X → an FTS5 query that needs EVERY word of X close together (forgetting
    must not sweep up exchanges that only share one common word with X)."""
    words = about_words(text)
    if not words:
        return ""
    terms = [f'"{about_stem(w)}"*' if len(w) >= 6 else f'"{w}"' for w in words]
    if len(terms) == 1:
        return terms[0]
    return "NEAR(" + " ".join(terms) + f", {3 + len(terms)})"


_STOP = set("""
a an and are as at be been but by can could did do does doing done for from had has have having he her here hers him his
how i i'm im if in into is it it's its just know like me mean my myself no not now of off oh ok okay on or our ours out
please really right say said she so some talk talked tell than that that's the their them then there these they thing
things think this those to too um uh up us very was we well were what when where which who why will with would yeah yes
you your yours about again also all any because before being both each few further more most other over own same should
such through under until while ora aura hey hi hello
""".split())


class MemDB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=5.0, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            c = self.conn
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            c.executescript(_SCHEMA)
            ver = c.execute("PRAGMA user_version").fetchone()[0]
            if ver < SCHEMA_VERSION:
                c.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        log.info("archive open: %s (schema v%d)", self.path, SCHEMA_VERSION)

    # ------------------------------------------------------------------ basics
    def close(self) -> None:
        with self._lock:
            try:
                self.conn.execute("PRAGMA optimize")
            except Exception:
                pass
            self.conn.close()

    def _tx(self):
        return _Tx(self)

    # ---------------------------------------------------------------- sessions
    def ensure_session(self, session_id: str, started: Optional[str] = None) -> None:
        if started is None:
            st = session_start(session_id)
            started = st.isoformat() if st else now_iso()
        with self._lock:
            self.conn.execute("INSERT OR IGNORE INTO sessions(id, started) VALUES (?, ?)", (session_id, started))

    def end_session(self, session_id: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE sessions SET ended=(SELECT max(ts) FROM turns WHERE session_id=?), "
                "turns=(SELECT count(*) FROM turns WHERE session_id=?) WHERE id=?",
                (session_id, session_id, session_id))

    # ------------------------------------------------------------------- turns
    def add_turn(self, session_id: str, t: str, user: str, assistant: str, *, ts: Optional[str] = None,
                 route: Optional[str] = None, barged_in: Optional[bool] = None,
                 first_audio_ms: Optional[float] = None, source: str = "live") -> Optional[int]:
        """Insert one exchange. Returns its id, or None if it already exists or
        was forgotten (tombstoned)."""
        user, assistant = (user or "").strip(), (assistant or "").strip()   # same as import → same key
        key = turn_key(session_id, t, user, assistant)
        with self._lock:
            if self.conn.execute("SELECT 1 FROM tombstones WHERE kind IN ('turn','session') AND ref IN (?, ?)",
                                 (key, session_id)).fetchone():
                return None
            self.ensure_session(session_id)
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO turns(key, session_id, ts, user, assistant, route, barged_in, first_audio_ms, source) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (key, session_id, ts or turn_ts(session_id, t), user, assistant, route,
                 None if barged_in is None else int(bool(barged_in)),
                 None if first_audio_ms is None else int(round(first_audio_ms)), source))
            if not cur.rowcount:
                return None
            self.conn.execute("UPDATE sessions SET turns=turns+1, ended=? WHERE id=?", (ts or turn_ts(session_id, t), session_id))
            return cur.lastrowid

    def get_turns(self, ids: Sequence[int]) -> List[dict]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        with self._lock:
            rows = self.conn.execute(f"SELECT * FROM turns WHERE id IN ({q})", list(ids)).fetchall()
        by = {r["id"]: dict(r) for r in rows}
        return [by[i] for i in ids if i in by]

    def session_turns(self, session_id: str) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM turns WHERE session_id=? ORDER BY ts, id", (session_id,))]

    def search_turns(self, text: str, limit: int = 20) -> List[Tuple[int, float]]:
        """BM25 keyword search → [(turn id, score)], best first; score higher = better."""
        q = fts_query(text)
        if not q:
            return []
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT rowid, bm25(turns_fts) AS r FROM turns_fts WHERE turns_fts MATCH ? ORDER BY r LIMIT ?",
                    (q, limit)).fetchall()
            except sqlite3.OperationalError as exc:
                log.warning("keyword search failed for %r: %s", q, exc)
                return []
        return [(int(r[0]), -float(r[1])) for r in rows]

    def turn_ids_between(self, start: str, end: str, exclude_session: str = "") -> List[int]:
        """A10.3: ids of exchanges whose ts falls in start..end (ISO, inclusive)."""
        with self._lock:
            return [r[0] for r in self.conn.execute(
                "SELECT id FROM turns WHERE ts >= ? AND ts <= ? AND session_id != ? ORDER BY ts, id",
                (start, end, exclude_session))]

    def next_turn(self, turn_id: int) -> Optional[dict]:
        with self._lock:
            r = self.conn.execute(
                "SELECT n.* FROM turns t JOIN turns n ON n.session_id = t.session_id AND n.id > t.id "
                "WHERE t.id = ? ORDER BY n.id LIMIT 1", (turn_id,)).fetchone()
        return dict(r) if r else None

    def prev_turn(self, turn_id: int) -> Optional[dict]:
        """The exchange just before `turn_id` in the same session (an interview
        answer's question is the previous row's assistant line)."""
        with self._lock:
            r = self.conn.execute(
                "SELECT p.* FROM turns t JOIN turns p ON p.session_id = t.session_id AND p.id < t.id "
                "WHERE t.id = ? ORDER BY p.id DESC LIMIT 1", (turn_id,)).fetchone()
        return dict(r) if r else None

    # ----------------------------------------------------------------- forgetting
    def forget_turn(self, turn_id: int) -> bool:
        with self._lock, self._tx():
            row = self.conn.execute("SELECT key, session_id FROM turns WHERE id=?", (turn_id,)).fetchone()
            if not row:
                return False
            self.conn.execute("INSERT OR IGNORE INTO tombstones(kind, ref, ts) VALUES ('turn', ?, ?)", (row["key"], now_iso()))
            self.conn.execute("DELETE FROM vectors WHERE kind='turn' AND ref_id=?", (turn_id,))
            self.conn.execute("DELETE FROM turns WHERE id=?", (turn_id,))
            self.conn.execute("UPDATE sessions SET turns=max(turns-1,0) WHERE id=?", (row["session_id"],))
        log.info("archive: forgot turn %d", turn_id)
        return True

    def forget_session(self, session_id: str) -> int:
        with self._lock, self._tx():
            ids = [r[0] for r in self.conn.execute("SELECT id FROM turns WHERE session_id=?", (session_id,))]
            self.conn.execute("INSERT OR IGNORE INTO tombstones(kind, ref, ts) VALUES ('session', ?, ?)", (session_id, now_iso()))
            if ids:
                q = ",".join("?" * len(ids))
                self.conn.execute(f"DELETE FROM vectors WHERE kind='turn' AND ref_id IN ({q})", ids)
            ep = self.conn.execute("SELECT id FROM episodes WHERE session_id=?", (session_id,)).fetchone()
            if ep:
                self.conn.execute("DELETE FROM vectors WHERE kind='episode' AND ref_id=?", (ep[0],))
                self.conn.execute("DELETE FROM episodes WHERE id=?", (ep[0],))
            self.conn.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
            self.conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            self.conn.execute("DELETE FROM imported_files WHERE name=?", (session_id + ".jsonl",))
        log.info("archive: forgot session %s (%d turn(s))", session_id, len(ids))
        return len(ids)

    # ------------------------------------------------------------------ vectors
    def turns_missing_vectors(self, model: str, limit: int = 64) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT t.id, t.user, t.assistant, t.source, (SELECT p.assistant FROM turns p WHERE "
                "p.session_id = t.session_id AND p.id < t.id ORDER BY p.id DESC LIMIT 1) AS prev_assistant "
                "FROM turns t LEFT JOIN vectors v "
                "ON v.kind='turn' AND v.ref_id=t.id AND v.model=? WHERE v.ref_id IS NULL ORDER BY t.id LIMIT ?",
                (model, limit))]

    def drop_interview_turn_vectors(self) -> int:
        """A10.3 one-time fix: interview answers were embedded with the NEXT
        question; drop them so the worker re-embeds question + answer."""
        if self.kv_get("vec_interview_v2"):
            return 0
        with self._lock, self._tx():
            n = self.conn.execute("DELETE FROM vectors WHERE kind='turn' AND ref_id IN "
                                  "(SELECT id FROM turns WHERE source='interview')").rowcount
        self.kv_set("vec_interview_v2", "1")
        return n

    def put_vectors(self, kind: str, model: str, items: Iterable[Tuple[int, "object"]]) -> int:
        import numpy as np
        n = 0
        with self._lock, self._tx():
            for ref_id, vec in items:
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                self.conn.execute("INSERT OR REPLACE INTO vectors(kind, ref_id, model, dim, vec) VALUES (?,?,?,?,?)",
                                  (kind, int(ref_id), model, int(v.shape[0]), v.tobytes()))
                n += 1
        return n

    def load_vectors(self, kind: str, model: str):
        """→ (ids int64[n], matrix float32[n, dim]) — dim 0 when empty."""
        import numpy as np
        with self._lock:
            rows = self.conn.execute("SELECT ref_id, dim, vec FROM vectors WHERE kind=? AND model=? ORDER BY ref_id",
                                     (kind, model)).fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        dim = rows[0][1]
        rows = [r for r in rows if r[1] == dim]
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        mat = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), dim).copy()
        return ids, mat

    # ---------------------------------------------------------------- episodes
    def session_info(self, session_id: str) -> Optional[dict]:
        with self._lock:
            r = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(r) if r else None

    def sessions_needing_episode(self, exclude: Sequence[str] = (), limit: int = 1000) -> List[dict]:
        """Sessions with turns and no episode — or an episode older than the
        session's last turn (more was said after it was built). Newest first."""
        ex = list(exclude) or [""]
        q = ",".join("?" * len(ex))
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT s.id, s.started, s.ended, s.turns, e.id AS episode_id, e.created AS episode_created "
                "FROM sessions s LEFT JOIN episodes e ON e.session_id = s.id "
                f"WHERE s.turns > 0 AND s.id NOT IN ({q}) "
                "AND (e.id IS NULL OR (s.ended IS NOT NULL AND e.created < s.ended)) "
                "ORDER BY s.started DESC LIMIT ?", (*ex, limit))]

    def sessions_with_turns(self, exclude: Sequence[str] = ()) -> int:
        """D4 step 3: how many sessions can have an episode (the "of" in Building memory n / m)."""
        ex = list(exclude) or [""]
        q = ",".join("?" * len(ex))
        with self._lock:
            return int(self.conn.execute(f"SELECT count(*) FROM sessions WHERE turns > 0 AND id NOT IN ({q})", ex).fetchone()[0])

    def upsert_episode(self, session_id: str, *, date: str, title: str, summary: str, topics: str = "",
                       decisions: str = "", open_threads: str = "", model: Optional[str] = None,
                       created: Optional[str] = None) -> int:
        """→ episode id, or -1 when the session was forgotten meanwhile (O4 #10: a chat
        deleted while its episode was being built used to come back as an episode)."""
        with self._lock, self._tx():
            if (self.conn.execute("SELECT 1 FROM tombstones WHERE kind='session' AND ref=?", (session_id,)).fetchone()
                    or not self.conn.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone()):
                return -1
            self.conn.execute(
                "INSERT INTO episodes(session_id, date, title, summary, topics, decisions, open_threads, model, created) "
                "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(session_id) DO UPDATE SET date=excluded.date, "
                "title=excluded.title, summary=excluded.summary, topics=excluded.topics, decisions=excluded.decisions, "
                "open_threads=excluded.open_threads, model=excluded.model, created=excluded.created",
                (session_id, date, title, summary, topics, decisions, open_threads, model, created or now_iso()))
            eid = self.conn.execute("SELECT id FROM episodes WHERE session_id=?", (session_id,)).fetchone()[0]
            self.conn.execute("UPDATE sessions SET episode_id=? WHERE id=?", (eid, session_id))
            self.conn.execute("DELETE FROM vectors WHERE kind='episode' AND ref_id=?", (eid,))   # re-embed the new text
        return eid

    def get_episode(self, session_id: str) -> Optional[dict]:
        with self._lock:
            r = self.conn.execute("SELECT * FROM episodes WHERE session_id=?", (session_id,)).fetchone()
        return dict(r) if r else None

    def recent_episodes(self, n: int = 3, exclude: Sequence[str] = ()) -> List[dict]:
        ex = list(exclude) or [""]
        q = ",".join("?" * len(ex))
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                f"SELECT e.* FROM episodes e JOIN sessions s ON s.id = e.session_id WHERE e.session_id NOT IN ({q}) "
                "ORDER BY s.started DESC LIMIT ?", (*ex, n))]

    def episodes_by_ids(self, ids: Sequence[int]) -> List[dict]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        with self._lock:
            return [dict(r) for r in self.conn.execute(f"SELECT * FROM episodes WHERE id IN ({q})", list(ids))]

    def episodes_between(self, start: str, end: str) -> List[dict]:
        """Episodes dated start..end inclusive (YYYY-MM-DD), oldest first, each with
        its conversation's exchange count as `turns` (A10.5: a whole-day question
        leads with the longest conversations, not whichever came last)."""
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT e.*, coalesce(s.turns, 0) AS turns FROM episodes e LEFT JOIN sessions s ON s.id = e.session_id "
                "WHERE e.date >= ? AND e.date <= ? ORDER BY e.date, e.id", (start, end))]

    def search_episodes(self, text: str, limit: int = 10) -> List[Tuple[int, float]]:
        q = fts_query(text)
        if not q:
            return []
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT rowid, bm25(episodes_fts) FROM episodes_fts WHERE episodes_fts MATCH ? "
                    "ORDER BY bm25(episodes_fts) LIMIT ?", (q, limit)).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(r[0], -r[1]) for r in rows]

    def episodes_missing_vectors(self, model: str, limit: int = 64) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT e.id, e.title, e.summary, e.topics FROM episodes e LEFT JOIN vectors v "
                "ON v.kind='episode' AND v.ref_id=e.id AND v.model=? WHERE v.ref_id IS NULL ORDER BY e.id LIMIT ?",
                (model, limit))]

    # ----------------------------------------------------------------- profile
    def log_profile(self, section: str, line: str, source: str, action: str,
                    evidence_turn: Optional[int] = None) -> None:
        with self._lock:
            self.conn.execute("INSERT INTO profile_log(ts, section, line, source, action, evidence_turn) "
                              "VALUES (?,?,?,?,?,?)", (now_iso(), section, line, source, action, evidence_turn))

    def profile_history(self, limit: int = 200) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT * FROM profile_log ORDER BY id DESC LIMIT ?", (limit,))]

    def interaction_rows(self, limit: int = 5000) -> List[dict]:
        """Newest `limit` real exchanges (not interview / work) for the L5 stats."""
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                "SELECT ts, user, assistant, barged_in, route FROM turns "
                "WHERE source IN ('live','backfill') AND coalesce(route,'') != 'work' ORDER BY ts DESC LIMIT ?",
                (limit,))]

    # ------------------------------------------------------------------ import
    def import_jsonl(self, path: Path) -> Tuple[int, int]:
        """Bring one transcript into the archive. → (lines read, rows added).
        Skips the file when its size/mtime haven't changed since last time."""
        path = Path(path)
        try:
            st = path.stat()
        except FileNotFoundError:
            return 0, 0
        sid = path.stem
        with self._lock:
            if self.conn.execute("SELECT 1 FROM tombstones WHERE kind='session' AND ref=?", (sid,)).fetchone():
                return 0, 0
            seen = self.conn.execute("SELECT size, mtime FROM imported_files WHERE name=?", (path.name,)).fetchone()
            if seen and seen["size"] == st.st_size and abs(seen["mtime"] - st.st_mtime) < 1e-6:
                return 0, 0
        lines = added = 0
        prev: Optional[_dt.datetime] = None
        recs = []
        with open(path, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                user, asst = (rec.get("user") or "").strip(), (rec.get("assistant") or "").strip()
                if not user:
                    continue
                lines += 1
                ts = turn_ts(sid, rec.get("t", ""), prev)
                prev = _dt.datetime.fromisoformat(ts)
                recs.append((rec.get("t", ""), user, asst, ts, rec))
        with self._lock, self._tx():
            self.ensure_session(sid)
            for t, user, asst, ts, rec in recs:
                if self.add_turn(sid, t, user, asst, ts=ts, source=rec.get("source") or "backfill",
                                 route=rec.get("route"), barged_in=rec.get("barged_in"),
                                 first_audio_ms=rec.get("first_audio_ms")) is not None:
                    added += 1
            self.conn.execute(
                "UPDATE sessions SET turns=(SELECT count(*) FROM turns WHERE session_id=?), "
                "ended=(SELECT max(ts) FROM turns WHERE session_id=?) WHERE id=?", (sid, sid, sid))
            self.conn.execute("INSERT OR REPLACE INTO imported_files(name, size, mtime, rows) VALUES (?,?,?,?)",
                              (path.name, st.st_size, st.st_mtime, lines))
        return lines, added

    def import_conversations(self, folder: Path) -> dict:
        files = sorted(Path(folder).glob("chat-*.jsonl"))
        lines = added = touched = 0
        for f in files:
            n, a = self.import_jsonl(f)
            lines += n
            added += a
            touched += bool(n)
        return {"files": len(files), "read": touched, "lines": lines, "added": added}

    # ------------------------------------------------------------- A10.4 memory tab
    def last_turn(self, session_id: str) -> Optional[dict]:
        """Newest spoken exchange of a session ("forget that"); interview rows never count."""
        with self._lock:
            r = self.conn.execute("SELECT * FROM turns WHERE session_id=? AND source != 'interview' "
                                  "ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
        return dict(r) if r else None

    def drop_episode(self, session_id: str) -> Optional[int]:
        """Delete a session's episode (+ its vector) so the idle worker rebuilds it
        from the exchanges that are left. → the old episode id, or None."""
        with self._lock, self._tx():
            r = self.conn.execute("SELECT id FROM episodes WHERE session_id=?", (session_id,)).fetchone()
            if not r:
                return None
            self.conn.execute("DELETE FROM vectors WHERE kind='episode' AND ref_id=?", (r[0],))
            self.conn.execute("DELETE FROM episodes WHERE id=?", (r[0],))
            self.conn.execute("UPDATE sessions SET episode_id=NULL WHERE id=?", (session_id,))
        return int(r[0])

    def update_episode_text(self, episode_id: int, title: str, summary: str) -> bool:
        """Grant's own wording for an episode (Memory › Timeline). The vector is
        dropped so the worker re-embeds the new text."""
        with self._lock, self._tx():
            cur = self.conn.execute("UPDATE episodes SET title=?, summary=? WHERE id=?",
                                    (title, summary, int(episode_id)))
            if not cur.rowcount:
                return False
            self.conn.execute("DELETE FROM vectors WHERE kind='episode' AND ref_id=?", (int(episode_id),))
        return True

    def session_turn_count(self, session_id: str) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT count(*) FROM turns WHERE session_id=?", (session_id,)).fetchone()[0])

    def profile_lines_citing(self, turn_ids: Sequence[int]) -> List[dict]:
        """Learned profile lines whose evidence is one of these exchanges."""
        if not turn_ids:
            return []
        q = ",".join("?" * len(turn_ids))
        with self._lock:
            return [dict(r) for r in self.conn.execute(
                f"SELECT section, line, evidence_turn FROM profile_log WHERE action='add' AND evidence_turn IN ({q})",
                [int(i) for i in turn_ids])]

    def turns_about(self, text: str, limit: int = 5000) -> List[int]:
        """Every exchange that mentions X (all of X's words, close together)."""
        q = about_query(text)
        if not q:
            return []
        with self._lock:
            try:
                return [int(r[0]) for r in self.conn.execute(
                    "SELECT rowid FROM turns_fts WHERE turns_fts MATCH ? LIMIT ?", (q, limit))]
            except sqlite3.OperationalError as exc:
                log.warning("forget search failed for %r: %s", q, exc)
                return []

    def episodes_about(self, text: str, limit: int = 1000) -> List[int]:
        q = about_query(text)
        if not q:
            return []
        with self._lock:
            try:
                return [int(r[0]) for r in self.conn.execute(
                    "SELECT rowid FROM episodes_fts WHERE episodes_fts MATCH ? LIMIT ?", (q, limit))]
            except sqlite3.OperationalError as exc:
                log.warning("forget search (episodes) failed for %r: %s", q, exc)
                return []

    def timeline(self, limit: int = 30, offset: int = 0) -> Tuple[int, List[dict]]:
        """Sessions newest first with their episode → (total, rows)."""
        with self._lock:
            total = int(self.conn.execute("SELECT count(*) FROM sessions WHERE turns > 0").fetchone()[0])
            rows = [dict(r) for r in self.conn.execute(
                "SELECT s.id, s.started, s.ended, s.turns, e.id AS episode_id, e.date, e.title, e.summary, "
                "e.topics, e.decisions, e.open_threads, e.model FROM sessions s "
                "LEFT JOIN episodes e ON e.session_id = s.id WHERE s.turns > 0 "
                "ORDER BY s.started DESC, s.id DESC LIMIT ? OFFSET ?", (int(limit), int(offset)))]
        return total, rows

    # ------------------------------------------------------------------ status
    # --------------------------------------------------------------- interview (A10.2b)
    def interview_rows(self) -> dict:
        """qid → row dict (follow-ups are '<qid>+f')."""
        with self._lock:
            return {r["qid"]: dict(r) for r in self.conn.execute("SELECT * FROM interview")}

    def interview_set(self, qid: str, section: str, question: str, status: str,
                      answer: Optional[str] = None, ts: Optional[str] = None) -> None:
        """Upsert one question's row. answer=None keeps the stored answer."""
        with self._lock:
            self.conn.execute(
                "INSERT INTO interview(qid, section, question, answer, ts, status) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(qid) DO UPDATE SET section=excluded.section, question=excluded.question, "
                "answer=COALESCE(excluded.answer, interview.answer), ts=excluded.ts, status=excluded.status",
                (qid, section, question, answer, ts or now_iso(), status))

    def interview_reset(self, section: Optional[str] = None) -> int:
        """Forget the interview state of one section (or all of it). The
        archive keeps what was said."""
        with self._lock:
            if section is None:
                return self.conn.execute("DELETE FROM interview").rowcount
            return self.conn.execute("DELETE FROM interview WHERE section=?", (section,)).rowcount

    def kv_get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            r = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def kv_set(self, key: str, value: Optional[str]) -> None:
        with self._lock:
            if value is None:
                self.conn.execute("DELETE FROM kv WHERE key=?", (key,))
            else:
                self.conn.execute("INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)", (key, str(value)))

    def counts(self) -> dict:
        with self._lock:
            one = lambda sql, *a: self.conn.execute(sql, a).fetchone()[0]  # noqa: E731
            return {
                "sessions": one("SELECT count(*) FROM sessions"),
                "turns": one("SELECT count(*) FROM turns"),
                "vectors": one("SELECT count(*) FROM vectors WHERE kind='turn'"),
                "episodes": one("SELECT count(*) FROM episodes"),
                "forgotten": one("SELECT count(*) FROM tombstones"),
                "first": one("SELECT min(ts) FROM turns"),
                "last": one("SELECT max(ts) FROM turns"),
            }


class _Tx:
    """BEGIN/COMMIT around a block; nested use (RLock re-entry) is a no-op."""
    def __init__(self, db: MemDB):
        self.db = db
        self.outer = False

    def __enter__(self):
        if not self.db.conn.in_transaction:
            self.db.conn.execute("BEGIN")
            self.outer = True
        return self

    def __exit__(self, et, ev, tb):
        if self.outer:
            self.db.conn.execute("ROLLBACK" if et else "COMMIT")
        return False
