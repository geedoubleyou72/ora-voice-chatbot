"""
A10.1 — bring every past conversation into memory/ora.db and check the counts.

    python tools/memory_backfill.py                 # real memory folder, + vectors
    python tools/memory_backfill.py --no-vectors    # archive + full-text only
    python tools/memory_backfill.py --db %TEMP%\\t.db  # dry run into another file
    python tools/memory_backfill.py --episodes      # A10.2: + an episode for every session now
                                                    #   (LM Studio up, ORA closed; --limit N for a sample)

ORA does the same thing by itself at every launch (idempotent) and builds
episodes in the background while idle; --episodes just does it all at once. This tool is
for checking: it prints per-file line counts against archive rows and exits 1
on any mismatch that isn't explained by a forgotten (tombstoned) exchange.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ora import memdb  # noqa: E402


def jsonl_keys(path: Path) -> list:
    keys = []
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
            if user:
                keys.append(memdb.turn_key(path.stem, rec.get("t", ""), user, asst))
    return keys


def sandbox(mem: Path, db_path: Path) -> Path:
    """O4 #28: a --db dry run must not touch the real memory folder. Episodes learn lines
    into profile.md and measure interaction patterns — give them a copy beside the test db."""
    import shutil
    box = db_path.parent / f"{db_path.stem}-memory"
    box.mkdir(parents=True, exist_ok=True)
    for f in mem.iterdir():
        if f.is_file() and f.suffix.lower() in (".md", ".json"):
            shutil.copy2(f, box / f.name)
    if (mem / "_pre_a10").is_dir() and not (box / "_pre_a10").exists():
        shutil.copytree(mem / "_pre_a10", box / "_pre_a10")
    print(f"dry run: profile + memory files copied to {box} — the real {mem} is left alone")
    return box


def run_episodes(db, mem: Path, limit: int) -> int:
    """Build every missing episode now (what ORA otherwise does while idle). → failures."""
    import asyncio
    from ora import config, episodes, memory
    from ora.llm import LmStudio
    config.MEMORY_DIR = str(mem)
    memory.ensure_dirs()                                   # first run: profile.md migration
    memory._archive["db"] = db
    llm = LmStudio()

    async def go() -> int:
        st = await llm.probe()
        if not st.get("ok"):
            print(f"episodes: SKIPPED — LM Studio not answering at {config.LLM_BASE_URL}")
            return 1
        w = episodes.EpisodeWorker(llm, memory, turn_active=lambda: False, idle_for=lambda: float("inf"))
        rows = db.sessions_needing_episode(limit=limit or 100000)
        print(f"episodes: {len(rows)} session(s) to build with {llm.model()}")
        fails, t0 = 0, time.perf_counter()
        for i, r in enumerate(rows, 1):
            try:
                await w.build(r["id"])
                e = db.get_episode(r["id"]) or {}
                print(f"  {i:>3}/{len(rows)} {r['id']} · {e.get('date', '')} · {e.get('title', '')}")
            except Exception as exc:
                fails += 1
                print(f"  {i:>3}/{len(rows)} {r['id']} FAILED — {exc}")
        memory.update_patterns()
        await llm.aclose()
        c = db.counts()
        print(f"episodes: {c['episodes']}/{c['sessions']} session(s) have one; {fails} failed; "
              f"{(time.perf_counter() - t0):.0f} s; profile → {mem / 'profile.md'}")
        return 1 if fails else 0

    try:
        return asyncio.run(go())
    finally:
        memory._archive["db"] = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-dir", default=str(ROOT / "memory"))
    ap.add_argument("--db", default="")
    ap.add_argument("--no-vectors", action="store_true")
    ap.add_argument("--episodes", action="store_true", help="build missing episodes + profile lines via LM Studio")
    ap.add_argument("--limit", type=int, default=0, help="with --episodes: at most N sessions")
    a = ap.parse_args()

    mem = Path(a.memory_dir)
    conv = mem / "conversations"
    db_path = Path(a.db) if a.db else mem / "ora.db"
    t0 = time.perf_counter()
    db = memdb.MemDB(db_path)
    imp = db.import_conversations(conv)
    print(f"import: {imp['files']} file(s), read {imp['read']}, {imp['lines']} line(s), added {imp['added']} "
          f"in {(time.perf_counter() - t0) * 1000:.0f} ms → {db_path}")

    bad = expected = 0
    for f in sorted(conv.glob("chat-*.jsonl")):
        keys = jsonl_keys(f)
        expected += len(keys)
        with db._lock:
            if db.conn.execute("SELECT 1 FROM tombstones WHERE kind='session' AND ref=?", (f.stem,)).fetchone():
                continue
            have = sum(bool(db.conn.execute("SELECT 1 FROM turns WHERE key=? UNION ALL "
                                            "SELECT 1 FROM tombstones WHERE kind='turn' AND ref=?", (k, k)).fetchone())
                       for k in set(keys))
        if have != len(set(keys)):
            print(f"  MISMATCH {f.name}: {len(set(keys))} exchange(s) in jsonl, {have} archived or forgotten")
            bad += 1
    c = db.counts()
    print(f"archive: {c['sessions']} session(s), {c['turns']} exchange(s), {c['forgotten']} forgotten, "
          f"{c['first']} → {c['last']}; jsonl total {expected}")

    if not a.no_vectors:
        from ora.embed import Embedder, vector_text
        e = Embedder()
        if not e.load():
            print(f"vectors: SKIPPED — {e.failed}")
        else:
            t1, n = time.perf_counter(), 0
            db.drop_interview_turn_vectors()
            while True:
                rows = db.turns_missing_vectors(e.model_name, 64)
                if not rows:
                    break
                vecs = e.encode([vector_text(r) for r in rows])
                n += db.put_vectors("turn", e.model_name, zip((r["id"] for r in rows), vecs))
            c = db.counts()
            print(f"vectors: {n} new in {(time.perf_counter() - t1) * 1000:.0f} ms on {e.device}; "
                  f"{c['vectors']}/{c['turns']} exchange(s) have one")
    if a.episodes:
        bad += run_episodes(db, sandbox(mem, db_path) if a.db else mem, a.limit)
    db.close()
    print("BACKFILL OK" if not bad else f"BACKFILL: {bad} mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
