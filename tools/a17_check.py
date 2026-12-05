"""A17 N0 — natural speaking feel: measure before changing anything.

Run with ORA CLOSED:  tools\\a17_check.bat   (~1 min; first run downloads ~8 MB)

  1. Smart Turn v3 — downloads the CPU (int8) ONNX build from
     pipecat-ai/smart-turn-v3 into models/smart-turn/, prints sha256 + size,
     loads it and times 20 scores (CPU, 1 thread).
  2. Turbo tags — loads Chatterbox Turbo's tokenizer from the Hugging Face
     cache and reports which of the 8 expressive tags are real tokens
     (decides N6).
  3. Classic baseline — from logs/metrics/{turns,playback}.jsonl and
     memory/conversations: first audio p50/p90, underrun share, clause-gap
     share, replies containing digits.
  4. Smart Turn shadow — if logs/metrics/turnend.jsonl exists (ORA has run
     with SMART_TURN = shadow): pauses, mid-thought cuts, what Smart Turn
     would have done. Run this again after a normal session for the verdict.

Output: console + logs/a17_check.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

METRICS = ROOT / "logs" / "metrics"
REPORT = ROOT / "logs" / "a17_check.txt"
MODEL_DIR = ROOT / "models" / "smart-turn"
REPO = "pipecat-ai/smart-turn-v3"
TAGS = ["[laugh]", "[chuckle]", "[sigh]", "[gasp]", "[cough]", "[sniff]", "[groan]", "[clear throat]"]

_out: list[str] = []


def say(line: str = "") -> None:
    print(line, flush=True)
    _out.append(line)


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def rows(name: str) -> list[dict]:
    p = METRICS / f"{name}.jsonl"
    out = []
    if not p.exists():
        return out
    with open(p, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------- 1
def smart_turn(offline: bool) -> None:
    say("== 1. Smart Turn v3 model")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    have = sorted(MODEL_DIR.glob("*.onnx"))
    if not offline:
        try:
            from huggingface_hub import hf_hub_download, list_repo_files
            files = list_repo_files(REPO)
            onnx = sorted(f for f in files if f.endswith(".onnx"))
            say(f"   repo files (.onnx): {', '.join(onnx) or 'none'}")
            cpu = [f for f in onnx if "cpu" in f.lower()] or onnx
            if not cpu:
                raise RuntimeError("no .onnx file in the repo")
            pick = cpu[-1]
            dest = MODEL_DIR / Path(pick).name
            if dest.exists():
                say(f"   already downloaded: {dest.name}")
            else:
                t0 = time.time()
                got = Path(hf_hub_download(REPO, pick, local_dir=str(MODEL_DIR)))
                if got.resolve() != dest.resolve():
                    dest.write_bytes(got.read_bytes())
                say(f"   downloaded {pick} in {time.time() - t0:.1f} s")
            have = sorted(MODEL_DIR.glob("*.onnx"))
        except Exception as exc:
            say(f"   DOWNLOAD FAILED: {type(exc).__name__}: {exc}")
    if not have:
        say("   no model in models/smart-turn/ — Smart Turn stays off (shadow logs 'no score')")
        return
    from ora import smartturn
    path = smartturn.model_path()
    say(f"   using {path.name} · {path.stat().st_size / 1e6:.1f} MB · sha256 {sha256(path)}")
    try:
        import numpy as np
        m = smartturn.SmartTurn(path)
        load_ms = m.load()
        rng = np.random.default_rng(7)
        clip = (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)
        ms = []
        for _ in range(20):
            _, t = m.score(clip)
            ms.append(t)
        p_sil, _ = m.score(np.zeros(16000 * 2, np.float32))
        say(f"   loaded in {load_ms:.0f} ms · input '{m.input_name}' · score p50 {pct(ms, .5):.1f} ms / p90 {pct(ms, .9):.1f} ms (CPU, 1 thread)")
        say(f"   sanity: p(silence) = {p_sil:.2f}")
    except Exception as exc:
        say(f"   LOAD FAILED: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------- 2
def turbo_tags() -> None:
    say("== 2. Turbo expressive tags")
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = sorted(hub.glob("models--ResembleAI--chatterbox-turbo*/snapshots/*"), key=lambda p: p.stat().st_mtime)
    if not snaps:
        say(f"   Turbo not in the HF cache ({hub}) — run ORA on Turbo once (N1), then re-run this")
        return
    snap = snaps[-1]
    say(f"   cache: {snap}")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(snap))
    except Exception as exc:
        files = ", ".join(sorted(p.name for p in snap.iterdir()))
        say(f"   tokenizer load failed: {type(exc).__name__}: {exc}")
        say(f"   snapshot files: {files}")
        return
    added = set(tok.get_added_vocab())
    real = []
    for t in TAGS:
        ids = tok.encode(t, add_special_tokens=False)
        one = len(ids) == 1 or t in added
        if one:
            real.append(t)
        say(f"   {t:<16} {'REAL token' if one else 'text':<10} ids={ids[:8]}")
    say(f"   → {len(real)}/{len(TAGS)} real: {' '.join(real) or 'none'}")
    want = ["[laugh]", "[chuckle]", "[sigh]"]
    ok = [t for t in want if t in real]
    say(f"   N6 needs {' '.join(want)} → {'OK' if len(ok) == len(want) else 'MISSING ' + ' '.join(t for t in want if t not in real)}")


# --------------------------------------------------------------------- 3
def baseline(days: int) -> None:
    say(f"== 3. Classic baseline (last {days} days)")
    cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
    turns = [r for r in rows("turns")
             if r.get("engine") == "classic" and (r.get("clause0_chars") or 0) > 0
             and r.get("first_audio_ms") is not None and str(r.get("t", "")) >= cutoff]
    if not turns:
        say("   no classic turns in that window")
    else:
        fa = [float(r["first_audio_ms"]) for r in turns]
        say(f"   turns {len(turns)} ({turns[0]['t'][:10]} → {turns[-1]['t'][:10]}) · first audio p50 {pct(fa, .5):.0f} ms / p90 {pct(fa, .9):.0f} ms")
        multi = [r for r in turns if (r.get("clauses") or 0) > 1]
        say(f"   multi-clause replies {len(multi)}/{len(turns)}")
    keys = {(r.get("run"), r.get("turn")) for r in turns}
    pb = [r for r in rows("playback") if (r.get("run"), r.get("turn")) in keys]
    if pb:
        under = [r for r in pb if (r.get("underruns") or 0) > 0]
        gaps = [float(r["gap_ms"]) for r in pb if (r.get("gap_ms") or 0) > 0]
        say(f"   playback rows {len(pb)} · underrun share {len(under) / len(pb):.0%} · clause-gap share {len(gaps) / len(pb):.0%}"
            + (f" (gap p50 {pct(gaps, .5):.0f} ms / p90 {pct(gaps, .9):.0f} ms)" if gaps else ""))
    conv = sorted((ROOT / "memory" / "conversations").glob("chat-*.jsonl"))
    replies = []
    for p in conv:
        stamp = p.stem[5:13]
        if f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}" < cutoff:
            continue
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    a = json.loads(line).get("assistant") or ""
                except Exception:
                    continue
                if a:
                    replies.append(a)
    if replies:
        dig = [a for a in replies if re.search(r"\d", a)]
        say(f"   replies {len(replies)} · with digits {len(dig)} ({len(dig) / len(replies):.0%}) — N5 speaks these as words")
        for a in dig[-5:]:
            m = re.search(r".{0,30}\d[\d:.,/%$°'\"apmAPM -]*.{0,20}", a)
            say(f"     e.g. …{(m.group(0) if m else a[:60]).strip()}…")


# --------------------------------------------------------------------- 4
def shadow() -> None:
    say("== 4. Smart Turn shadow (logs/metrics/turnend.jsonl)")
    rs = rows("turnend")
    if not rs:
        say("   no rows yet — start ORA, talk normally for a session, then run this again")
        return
    scored = [r for r in rs if r.get("p") is not None]
    say(f"   pauses {len(rs)} (scored {len(scored)}, no score {len(rs) - len(scored)}) · runs {len({r.get('run') for r in rs})}")
    errs = {r.get("err") for r in rs if r.get("err")}
    if errs:
        say(f"   errors: {'; '.join(sorted(e for e in errs if e))[:300]}")
    if not scored:
        return
    ms = [r["score_ms"] for r in scored if r.get("score_ms") is not None]
    say(f"   score time p50 {pct(ms, .5):.1f} ms / p90 {pct(ms, .9):.1f} ms")
    mine = [r for r in scored if not r.get("ora_speaking")]
    cont = [r for r in mine if r.get("outcome") == "continued"]
    ended = [r for r in mine if r.get("outcome") == "ended"]
    cuts = [r for r in ended if r.get("resumed")]
    quiet = [r for r in ended if r.get("resumed") is False]
    th = 0.5
    say(f"   (ORA silent only) continued {len(cont)} · ended {len(ended)} → he spoke again within 2 s {len(cuts)}, stayed quiet {len(quiet)}")
    if cuts:
        caught = [r for r in cuts if r["p"] < th]
        say(f"   mid-thought cuts by the 400 ms rule: {len(cuts)}/{len(ended)} ({len(cuts) / max(1, len(ended)):.0%}) — Smart Turn said WAIT on {len(caught)}/{len(cuts)}")
    if quiet:
        fast = [r for r in quiet if r["p"] >= th]
        say(f"   real ends: Smart Turn said END at 200 ms on {len(fast)}/{len(quiet)} ({len(fast) / len(quiet):.0%}) → ~200 ms sooner each")
    if cont:
        false = [r for r in cont if r["p"] >= th]
        say(f"   pauses he talked through: Smart Turn said END on {len(false)}/{len(cont)} — those would be new cut-offs (re-score at 800 ms in N2 catches some)")
    ps = [r["p"] for r in quiet]
    pc = [r["p"] for r in cuts + cont]
    if ps and pc:
        say(f"   p on real ends median {statistics.median(ps):.2f} vs on unfinished pauses median {statistics.median(pc):.2f}")
    live = [r for r in rs if r.get("decided")]
    if live:
        # N2: Smart Turn decided these (ORA quiet, SMART_TURN on)
        by = {k: sum(1 for r in live if r["decided"] == k) for k in ("smart", "rescore", "max_wait", "rule")}
        em = [r["end_ms"] for r in live if r.get("end_ms") is not None]
        lcuts = [r for r in live if r.get("resumed")]
        say(f"   ON (Smart Turn decided) {len(live)} ends: at 200 ms {by['smart']} · second look {by['rescore']} · max wait {by['max_wait']} · rule {by['rule']}")
        if em:
            say(f"   end of turn after silence p50 {pct(em, .5):.0f} ms / p90 {pct(em, .9):.0f} ms (old rule {rs[-1].get('rule_ms')} ms)")
        say(f"   he spoke again within 2 s after {len(lcuts)}/{len(live)} ({len(lcuts) / len(live):.0%}) — check each against what he said")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="skip the download; use models/smart-turn as is")
    ap.add_argument("--days", type=int, default=30, help="baseline window (default 30)")
    ap.add_argument("--only", choices=["model", "tags", "baseline", "shadow"], help="run one section")
    a = ap.parse_args()
    say(f"A17 check — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    steps = {"model": lambda: smart_turn(a.offline), "tags": turbo_tags,
             "baseline": lambda: baseline(a.days), "shadow": shadow}
    for k, fn in steps.items():
        if a.only and a.only != k:
            continue
        try:
            fn()
        except Exception as exc:
            say(f"   FAILED: {type(exc).__name__}: {exc}")
        say()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(_out) + "\n", encoding="utf-8")
    print(f"saved {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
