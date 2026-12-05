"""A10.1 archive: schema, import/idempotence, midnight roll, live+import dedupe,
keyword search, forget + tombstones, vectors, and memory.log_turn → ora.db with
the vector worker (fake embedder — no torch needed).
Run: python tests/test_memdb.py (temp dirs only — never touches memory/)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("httpx", types.ModuleType("httpx"))

import numpy as np  # noqa: E402

from ora import config, embed, memdb  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    PASS += bool(cond); FAIL += (not cond)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")


def write_jsonl(path: Path, rows):
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


tmp = Path(tempfile.mkdtemp(prefix="ora-a10-"))
conv = tmp / "conversations"
conv.mkdir()

# ---------------------------------------------------------------- schema
db = memdb.MemDB(tmp / "ora.db")
ok(db.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal", "WAL mode")
ok(db.conn.execute("PRAGMA user_version").fetchone()[0] == memdb.SCHEMA_VERSION, "schema version stamped")
tables = {r[0] for r in db.conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table')")}
ok({"sessions", "turns", "turns_fts", "episodes", "vectors", "profile_log", "interview", "tombstones"} <= tables, "all tables exist")

# ---------------------------------------------------------------- import + midnight roll
f1 = conv / "chat-20261003-233000.jsonl"
write_jsonl(f1, [
    {"t": "23:30:05", "user": "My truck is a blue roadster.", "assistant": "Nice, which year?"},
    {"t": "23:59:50", "user": "Yeah the turbo one.", "assistant": "Great car."},
    {"t": "00:01:10", "user": "I'm going to bed.", "assistant": "Good night, Grant."},
    {"t": "00:01:20", "user": "", "assistant": "(empty user lines are skipped)"},
    "not json",
])
f1.write_text(f1.read_text().replace('"not json"', "not json"))
n, a = db.import_jsonl(f1)
ok((n, a) == (3, 3), f"import: 3 lines read, 3 added ({n}, {a})")
rows = db.session_turns(f1.stem)
ok(rows[0]["ts"] == "2026-10-03T23:30:05" and rows[2]["ts"] == "2026-10-04T00:01:10", "past midnight rolls to the next day")
ok(rows[0]["source"] == "backfill" and rows[0]["route"] is None, "backfilled rows: source backfill, route unknown")
ok(db.import_jsonl(f1) == (0, 0), "unchanged file is skipped")

# live write of an exchange, then the same line lands in the jsonl → no duplicate
tid = db.add_turn(f1.stem, "00:02:00", "  Remind me about oil.  ", "Will do.", ts="2026-10-04T00:02:00",
                  route="local", barged_in=False, first_audio_ms=640.4)
ok(isinstance(tid, int), "live add_turn returns an id")
ok(db.add_turn(f1.stem, "00:02:00", "Remind me about oil.", "Will do.") is None, "same exchange again → ignored (stripped key)")
write_jsonl(f1, [{"t": "00:02:00", "user": "Remind me about oil.", "assistant": "Will do.", "route": "local"}])
n, a = db.import_jsonl(f1)
ok((n, a) == (4, 0), f"re-import after append: 4 read, 0 added — live row not duplicated ({n}, {a})")
r = db.get_turns([tid])[0]
ok(r["route"] == "local" and r["barged_in"] == 0 and r["first_audio_ms"] == 640, "live metadata stored")
s = db.conn.execute("SELECT turns, ended FROM sessions WHERE id=?", (f1.stem,)).fetchone()
ok(s["turns"] == 4 and s["ended"] == "2026-10-04T00:02:00", f"session row: 4 turns, ended at last ts ({tuple(s)})")

# ---------------------------------------------------------------- keyword search
f2 = conv / "chat-20261008-100000.jsonl"
write_jsonl(f2, [
    {"t": "10:00:01", "user": "Let's plan the Vegas trip for the Grand Prix.", "assistant": "Sure — flights first?"},
    {"t": "10:00:20", "user": "What's the weather like?", "assistant": "Sunny and 75."},
])
res = db.import_conversations(conv)
ok(res["files"] == 2 and res["added"] == 2, f"import_conversations: 2 files, 2 new ({res})")
hits = db.search_turns("what did we talk about my truck")
ok(hits and db.get_turns([hits[0][0]])[0]["user"].startswith("My truck"), "stopwords dropped: 'truck' found")
hits = db.search_turns("vegas grand prix")
ok(hits and "Vegas" in db.get_turns([hits[0][0]])[0]["user"], "multi-word search finds the Vegas exchange")
ok(db.search_turns("the a and of") == [], "all-stopword query → no search, no error")
ok(db.search_turns('quote " AND NEAR( oops') is not None, "FTS syntax characters can't break the query")
ok(memdb.fts_query("roadster's turbo") == '"roadster" OR "turbo"', "fts_query splits apostrophes like FTS5 does (O4 #25)")

# ---------------------------------------------------------------- vectors
rng = np.random.default_rng(1)
all_ids = [r["id"] for r in db.turns_missing_vectors("fake", 100)]
ok(len(all_ids) == 6, f"6 turns are missing vectors ({len(all_ids)})")
vecs = rng.normal(size=(6, 8)).astype(np.float32)
vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
db.put_vectors("turn", "fake", zip(all_ids, vecs))
ok(db.turns_missing_vectors("fake") == [], "after put: none missing")
ids, mat = db.load_vectors("turn", "fake")
ok(list(ids) == sorted(all_ids) and np.allclose(mat[np.argsort(np.argsort(all_ids))], vecs), "vectors round-trip")
idx = embed.VectorIndex(ids, mat)
top = idx.search(vecs[2], k=3)
ok(top[0][0] == all_ids[2] and abs(top[0][1] - 1.0) < 1e-5, "index: a vector finds itself first, score 1.0")
idx.remove([all_ids[2]])
ok(all(i != all_ids[2] for i, _ in idx.search(vecs[2], k=6)) and len(idx) == 5, "index remove")
idx.add([all_ids[2]], vecs[2:3])
idx.add([all_ids[2]], vecs[2:3])
ok(len(idx) == 6, "index add is an upsert (no duplicate ids)")
ok(idx.search(np.ones(5, dtype=np.float32)) == [], "dimension mismatch → empty, no error")
ok(embed.VectorIndex().search(vecs[0]) == [], "empty index search → empty")

# ---------------------------------------------------------------- forget
truck = db.search_turns("truck")[0][0]
ok(db.forget_turn(truck), "forget_turn")
ok(db.search_turns("truck") == [], "forgotten turn gone from full-text")
ok(db.conn.execute("SELECT count(*) FROM vectors WHERE ref_id=?", (truck,)).fetchone()[0] == 0, "…and its vector")
os.utime(f1, (time.time() + 5, time.time() + 5))       # force a re-read
n, a = db.import_jsonl(f1)
ok(a == 0 and db.search_turns("truck") == [], "tombstone: re-import does not bring it back")
gone = db.forget_session(f2.stem)
ok(gone == 2 and db.search_turns("vegas") == [], "forget_session removes its exchanges")
os.utime(f2, (time.time() + 9, time.time() + 9))
ok(db.import_jsonl(f2) == (0, 0), "forgotten session is never re-imported")
ok(db.add_turn(f2.stem, "10:05:00", "late line", "x") is None, "…nor written live")
c = db.counts()
ok(c["turns"] == 3 and c["forgotten"] == 2 and c["sessions"] == 1, f"counts {c}")
db.close()

# ---------------------------------------------------------------- memory.log_turn + worker
from ora import memlegacy as ML, memory as M  # noqa: E402

mem2 = Path(tempfile.mkdtemp(prefix="ora-a10-mem-"))
(mem2 / "conversations").mkdir()
write_jsonl(mem2 / "conversations" / "chat-20261001-090000.jsonl",
            [{"t": "09:00:0%d" % i, "user": f"old line {i} about fishing", "assistant": "ok"} for i in range(5)])
config.MEMORY_DIR = str(mem2)
config.ARCHIVE_ENABLED = True


class FakeEmb:
    model_name = "fake-8d"
    device = "cpu"
    failed = None

    def load(self):
        return True

    def encode(self, texts, *, query=False, batch=32):
        out = np.stack([np.random.default_rng(abs(hash(t)) % 2**32).normal(size=8) for t in texts]).astype(np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


embed.Embedder = FakeEmb
M.log_turn("before the archive opened", "fine")            # jsonl only
c = M.start_archive()
ok(c.get("turns") == 6, f"start_archive imports old file + the line logged before it opened ({c.get('turns')})")
M.log_turn("I like trout fishing", "Noted.", route="claude", barged_in=True, first_audio_ms=901.7)
dbm = M.archive_db()
for _ in range(100):
    e, ix = M.archive_index()
    if ix is not None and len(ix) == 7:
        break
    time.sleep(0.05)
e, ix = M.archive_index()
ok(ix is not None and len(ix) == 7, f"vector worker: backfilled 6 + embedded the live turn ({len(ix) if ix else None})")
row = dbm.get_turns([dbm.search_turns("trout")[0][0]])[0]
ok(row["route"] == "claude" and row["barged_in"] == 1 and row["first_audio_ms"] == 902 and row["source"] == "live",
   "log_turn metadata reaches ora.db")
line = json.loads((M._paths()["current"]).read_text(encoding="utf-8").splitlines()[-1])
ok(line.get("route") == "claude" and line.get("barged_in") is True, "…and the jsonl line (re-import keeps it)")
ok(M.counts().get("archive") == 7, "memory.counts() reports archive size")
ok(ML.delete_chat("chat-20261001-090000.jsonl") and dbm.search_turns("old line") == [] and len(ix) == 2,
   "Memory-tab delete_chat forgets in ora.db + RAM index")
M.stop_archive()
ok(M.archive_db() is None, "stop_archive closes cleanly")
M.log_turn("after close", "still logged")                # must not raise
ok("after close" in M._paths()["current"].read_text(encoding="utf-8"), "log_turn after close still writes the jsonl")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
