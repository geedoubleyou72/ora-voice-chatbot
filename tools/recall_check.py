"""
A10.3 recall check — the done-criterion probe (PLAN.md › A10: 10-question
recall check, ≤ 1 miss, 0 invented). Runs on wut-da-shop against the real
memory/ora.db with the real bge-small embedder; ORA can be open or closed.

    python tools\\recall_check.py              retrieval only (no LM Studio)
    python tools\\recall_check.py --answer     + ask the live brain each question
    python tools\\recall_check.py --questions my_questions.json
          [{"q": "what did we talk about the squat rack", "expect": "squat"}, …]

Default questions are built from your own episodes (10 sessions with a
topic), plus 5 "never talked about" probes that must find nothing. It prints
every hit with its score, the timing, and suggested floors for config.py.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ora import config, memdb, memory as M, profile as P, recall as R, settings  # noqa: E402
from ora.embed import Embedder, VectorIndex  # noqa: E402

NEGATIVE = ["do you remember what we said about the volcano on Mars",
            "what did we talk about the submarine I bought",
            "did I tell you about my trip to Antarctica",
            "remind me what we decided about the llama farm",
            "what did we discuss about my violin lessons"]
_IDK = re.compile(r"\b(?:don'?t|do not|can'?t|cannot) (?:remember|recall)|\bno (?:memory|record)\b|\bnot sure we\b|"
                  r"\bhaven'?t (?:talked|discussed)|\bdon'?t (?:think|believe) we\b|\bdoesn'?t ring a bell\b|"
                  r"\b(?:didn'?t|never) (?:happen|come up)|\bnever (?:talked|discussed|mentioned)|\bnothing (?:about|on) (?:that|it)\b", re.I)


def build_questions(db, n: int, seed: int) -> list:
    eps = [dict(r) for r in db.conn.execute(
        "SELECT e.*, s.turns FROM episodes e JOIN sessions s ON s.id = e.session_id WHERE s.turns >= 3 "
        "AND e.topics != '' ORDER BY e.date DESC")]
    random.Random(seed).shuffle(eps)
    out, seen = [], set()
    for e in eps:
        topic = e["topics"].splitlines()[0].strip()
        if not topic or topic.lower() in seen:
            continue
        seen.add(topic.lower())
        out.append({"q": f"what did we talk about {topic}?", "session": e["session_id"], "date": e["date"],
                    "expect": topic})
        if len(out) >= n:
            break
    return out


def ask(base: str, model: str, system: str, user: str) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "max_tokens": 160, "temperature": 0.3, "stream": False}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())["choices"][0]["message"]
    return re.sub(r"<think>.*?</think>", "", out.get("content") or "", flags=re.S).strip()


ROOT_LOG = Path(__file__).resolve().parents[1] / "logs" / "recall_check.txt"


class _Tee:
    """Everything printed also lands in logs/recall_check.txt, so Claude reads
    the result from the folder instead of Grant copying it out of a console."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()

    def __getattr__(self, name):                   # isatty, encoding, fileno … — progress bars ask (run 2026-10-10:
        return getattr(self.out, name)             # "'_Tee' object has no attribute 'isatty'" killed the embedder)


def _tee(path: Path) -> None:
    try:
        sys.stdout = _Tee(path)
    except Exception as exc:                       # the console still works
        print(f"(could not write {path}: {exc})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer", action="store_true", help="also ask the live brain in LM Studio")
    ap.add_argument("--questions", help="JSON list of {q, expect}")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--db", help="another ora.db (default memory/ora.db)")
    a = ap.parse_args()
    _tee(ROOT_LOG)
    print(f"recall_check {time.strftime('%Y-%m-%d %H:%M:%S')} args={vars(a)}")
    settings.load()
    db = memdb.MemDB(Path(a.db) if a.db else M._paths()["root"] / "ora.db")
    emb = Embedder()
    t0 = time.perf_counter()
    if not emb.load():
        print(f"embedder failed: {emb.failed} — checking keyword-only")
        emb = None
    else:
        emb.encode_one("warm up", query=True)
        print(f"embedder: {emb.model_name} on {emb.device} ({(time.perf_counter() - t0) * 1000:.0f} ms incl. load)")
    model = emb.model_name if emb else ""
    tidx = VectorIndex(*db.load_vectors("turn", model)) if emb else None
    eidx = VectorIndex(*db.load_vectors("episode", model)) if emb else None
    prof = P.load(M._paths()["profile"])
    pidx = R.ProfileIndex()
    pidx.update([(s, l.text, l.date) for s, l in prof.all() if s not in P.CORE and l.text], emb)
    print(f"archive: {db.counts()['turns']} exchange(s), {len(tidx or [])} turn vector(s), {len(eidx or [])} episode vector(s), "
          f"{len(pidx.items)} profile line(s) outside the core")

    qs = json.loads(Path(a.questions).read_text(encoding="utf-8")) if a.questions else build_questions(db, a.n, a.seed)
    probes = [dict(x, neg=False) for x in qs] + [{"q": q, "neg": True} for q in NEGATIVE]
    llm_base = config.LLM_BASE_URL
    llm_model = config.LLM_MODEL
    if a.answer and not llm_model:
        with urllib.request.urlopen(llm_base.rstrip("/") + "/models", timeout=10) as r:
            llm_model = json.loads(r.read())["data"][0]["id"]
        print(f"brain: {llm_model}")

    found = invented = 0
    times, pos_cos, neg_cos = [], [], []
    for p in probes:
        t1 = time.perf_counter()
        res = R.recall(p["q"], db=db, embedder=emb, turn_index=tidx, ep_index=eidx, profile_index=pidx)
        times.append((time.perf_counter() - t1) * 1000)
        print(f"\n{'NEG ' if p['neg'] else ''}Q: {p['q']}")
        print(f"   {res.summary()}")
        for h in res.hits:
            mark = "*" if (p.get("session") and h.session == p["session"]) or \
                          (p.get("expect") and p["expect"].lower() in h.line.lower()) else " "
            print(f"  {mark} {h.kind:7s} cos {('-' if h.cos is None else f'{h.cos:.3f}')} kw {h.bm25_rank}  {h.line[:150]}")
        if emb is not None:                      # raw meaning scores, before any floor
            qv = emb.encode_one(p["q"], query=True)
            raw = [s for _, s in (tidx.search(qv, 1) + eidx.search(qv, 1))]
            if p["neg"] and raw:
                neg_cos.append(max(raw))
            elif p.get("session"):
                ids = [r["id"] for r in db.session_turns(p["session"])]
                c = R._cos_for(tidx, qv, ids)
                if c:
                    pos_cos.append(max(c.values()))
        good = any((p.get("session") and h.session == p["session"]) or (p.get("expect") and p["expect"].lower() in h.line.lower())
                   for h in res.hits)
        if p["neg"]:
            if res.hits:
                print("   ^ never-talked probe passed the floor")
        else:
            found += good
            if not good:
                print("   MISS")
        if a.answer:
            system = config.SYSTEM_PROMPT + "\n\n" + P.core_text(prof)
            try:
                ans = ask(llm_base, llm_model, system, res.block + p["q"])
            except Exception as exc:
                ans = f"(LM Studio error: {exc})"
            print(f"   ORA: {ans[:300]}")
            if p["neg"] and not _IDK.search(ans):
                invented += 1
                print("   ^ INVENTED? (no 'don't remember') — read it")
    npos = len(qs)
    t_sorted = sorted(times)
    p50 = t_sorted[len(t_sorted) // 2]
    p95 = t_sorted[min(len(t_sorted) - 1, int(len(t_sorted) * 0.95))]
    print("\n" + "=" * 70)
    print(f"recall check: {found}/{npos} found ({npos - found} miss — pass ≤ 1)"
          + (f" · negatives answered without 'don't remember': {invented} (pass = 0)" if a.answer else ""))
    print(f"recall time incl. query embedding: p50 {p50:.1f} ms · p95 {p95:.1f} ms (cap {config.RECALL_TIMEOUT_MS} ms)")
    if pos_cos:
        print(f"meaning scores — best exchange of the right conversation: min {min(pos_cos):.3f} "
              f"median {sorted(pos_cos)[len(pos_cos) // 2]:.3f}"
              + (f" · never-talked probes, best match anywhere: max {max(neg_cos):.3f}" if neg_cos else ""))
        if neg_cos and min(pos_cos) > max(neg_cos):
            print(f"suggested RECALL_MIN_COS ≈ {(min(pos_cos) + max(neg_cos)) / 2:.2f} (now {config.RECALL_MIN_COS})")
    ok = (npos - found) <= 1 and (invented == 0 or not a.answer) and p95 <= config.RECALL_TIMEOUT_MS
    print("RECALL CHECK PASS" if ok else "RECALL CHECK: see above")
    db.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
