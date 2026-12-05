"""
A13 S2 — voiceprint report. Reads logs/metrics/speaker.jsonl, replays every
logged embedding against the CURRENT print for that mic (enrolled + learned),
and prints the accept rate per day and per line length, what the bars would let
through at small nudges, and a bar suggestion.

    python tools\\speaker_report.py               last 7 days, mic in settings
    python tools\\speaker_report.py --days 30
    python tools\\speaker_report.py --mic "Microphone (AT2020USB+)"

A13 S3 judge (Only me ON, a time window, today unless a date is given):
    python tools\\speaker_report.py --since 21:00 --until 21:12           your lines
    python tools\\speaker_report.py --since 21:13 --until 21:16 --other   a TV/YouTube clip

The suggestion assumes what you told ORA (A13): only your voice talks near the
mic. Lines logged while ORA was talking (her echo) and barge-in snapshots are
left out. It never changes anything — set the result in Tune › Advanced ›
"Voice match: nudge the bars", or re-learn a round.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ora import config, settings, voicebank as vb  # noqa: E402
from ora.speaker import emb_from_b64  # noqa: E402

S3_ALL, S3_SHORT, S3_OTHER = 0.97, 0.90, 0.95   # PLAN.md A13 done-criteria
TARGET = 0.95          # suggest bars that take ≥ 95 % of his lines in a bucket …
NUDGES = (-0.04, -0.02, 0.0, 0.02, 0.04)


def load_rows(path: Path, days: float) -> list:
    lo = time.time() - days * 86400
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            ts = vb._row_time(r)
            if ts is not None and ts >= lo:
                out.append(r)
    return out


def _when(s: str):
    """'21:05' (today), '21:05:30', or '2026-10-10 21:05' → epoch seconds."""
    s = (s or "").strip()
    if not s:
        return None
    if len(s) <= 8:
        s = time.strftime("%Y-%m-%d ") + s
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return time.mktime(time.strptime(s, fmt))
        except ValueError:
            pass
    raise SystemExit(f"can't read time {s!r} — use HH:MM or 'YYYY-MM-DD HH:MM'")


def in_window(rows: list, lo, hi) -> list:
    out = []
    for r in rows:
        ts = vb._row_time(r)
        if ts is None or (lo is not None and ts < lo) or (hi is not None and ts > hi):
            continue
        out.append(r)
    return out


def s3_judge(rows: list, key: str, other: bool, say) -> bool:
    """PLAN.md A13 S3: with Only me ON, what the gate did in the window, as logged.
    Lines while ORA talked (echo / your barge-ins) are counted apart."""
    gate = [r for r in rows if "score" in r and not r.get("barge") and not r.get("ora_speaking")
            and (not key or r.get("print") in (key, None))]
    shadow = sum(1 for r in gate if r.get("shadow"))
    live = [r for r in gate if not r.get("shadow")]
    echo = [r for r in rows if r.get("ora_speaking") and not r.get("barge")]
    say(f"S3 JUDGE — {'OTHER VOICE (a clip, not you)' if other else 'YOUR VOICE'} · {len(live)} gated line(s)"
        + (f" · {shadow} shadow line(s) skipped — Only me was OFF for them" if shadow else ""))
    if not live:
        say("  no gated lines in this window — was Only me on, and is the window right?")
        return False
    passed = True
    if other:
        ign = sum(1 for r in live if not r.get("ok"))
        rate = ign / len(live)
        ok = rate >= S3_OTHER
        passed &= ok
        say(f"  ignored {ign}/{len(live)} = {pct(rate)}   target ≥ {S3_OTHER:.0%}   {'PASS' if ok else 'FAIL'}")
        taken = sorted((r for r in live if r.get("ok")), key=lambda r: -float(r.get("score") or 0))[:5]
        for r in taken:
            say(f"    taken: {r.get('t')}  {float(r.get('secs') or 0):.1f}s  score {r.get('score')} vs bar {r.get('bar')}")
    else:
        acc = sum(1 for r in live if r.get("ok"))
        rate = acc / len(live)
        ok = rate >= S3_ALL
        passed &= ok
        say(f"  all lines   taken {acc}/{len(live)} = {pct(rate)}   target ≥ {S3_ALL:.0%}   {'PASS' if ok else 'FAIL'}")
        sh = [r for r in live if (r.get("bucket") or vb.bucket(float(r.get("secs") or 0))) == "short"]
        if sh:
            sa = sum(1 for r in sh if r.get("ok")) / len(sh)
            ok2 = sa >= S3_SHORT
            passed &= ok2
            say(f"  short lines taken {pct(sa)} of {len(sh)}   target ≥ {S3_SHORT:.0%}   {'PASS' if ok2 else 'FAIL'}")
        else:
            say("  short lines none in the window — say a few one-word lines (yes, stop, thanks)")
            passed = False
        for r in sorted((r for r in live if not r.get("ok")), key=lambda r: vb._row_time(r) or 0)[:8]:
            say(f"    ignored: {r.get('t')}  {float(r.get('secs') or 0):.1f}s  score {r.get('score')} vs bar {r.get('bar')}")
    if echo:
        say(f"  while ORA talked: {len(echo)} line(s), {sum(1 for r in echo if r.get('ok'))} taken (your barge-ins count here too)")
    say(f"  S3 {'PASS' if passed else 'NOT YET'}")
    say()
    return passed


def pct(x):
    return "  —  " if x is None else f"{100 * x:4.0f}%"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--mic", default="")
    ap.add_argument("--since", default="", help="S3: window start, HH:MM (today) or 'YYYY-MM-DD HH:MM'")
    ap.add_argument("--until", default="", help="S3: window end")
    ap.add_argument("--other", action="store_true", help="S3: the window holds another voice (clip), not you")
    ap.add_argument("--out", default=str(ROOT / "logs" / "speaker_report.txt"))
    a = ap.parse_args(argv)
    try:
        settings.load()
    except Exception as exc:
        print(f"(settings.json not read: {exc} — using defaults)")
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    mem = Path(config.MEMORY_DIR or str(config.ROOT / "memory")) / "voiceprints"
    banks = {}
    for f in sorted(mem.glob("*.npz")) if mem.is_dir() else []:
        if f.name.endswith(".tmp.npz"):
            continue
        try:
            b = vb.Bank.load(f)
            banks[b.key] = b
        except Exception as exc:
            say(f"! {f.name} unreadable: {exc}")
    if not banks:
        say("No new-style voiceprint yet — learn your voice in Tune › Ears › Voiceprint first.")
        return 1
    key = vb.mic_key(a.mic or config.AUDIO_INPUT_LABEL or "")
    bank = banks.get(key) or max(banks.values(), key=lambda b: str(b.info.get("created") or ""))
    bars = {k: round(v + float(getattr(config, "SPEAKER_BAR_NUDGE", 0.0)), 3) for k, v in bank.bars.items()}
    rows = load_rows(ROOT / "logs" / "metrics" / "speaker.jsonl", a.days)
    win = bool(a.since or a.until or a.other)
    if win:
        rows = in_window(rows, _when(a.since), _when(a.until))
    say(f"ORA voiceprint report — {time.strftime('%Y-%m-%d %H:%M')} — last {a.days:g} days")
    say(f"print: {bank.label or bank.key} · {bank.n} enrolled + {len(bank.learned)} learned · quality {bank.info.get('quality')}"
        f" · bars short {bars.get('short')} / mid {bars.get('mid')} / long {bars.get('long')}"
        + (f" (incl. nudge {config.SPEAKER_BAR_NUDGE:+.2f})" if getattr(config, "SPEAKER_BAR_NUDGE", 0.0) else ""))
    say()
    if win:
        say(f"window: {a.since or 'start'} → {a.until or 'now'} · {len(rows)} row(s)")
        s3_judge(rows, bank.key, a.other, say)
        if a.other:
            _write(a.out, lines)
            return 0

    # ---- as logged (what ORA did at the time)
    st = vb.stats(rows, bank.key, a.days)
    say(f"AS LOGGED (scored against this print): {st['lines']} lines · taken as you {pct(st['rate'])}"
        f" · ignored {st['ignored']} · would-ignore with Only me off {st['would_ignore']}")
    say("  " + " · ".join(f"{vb.BUCKETS[i]} {pct(v['rate'])} of {v['n']}" for i, v in enumerate(st["by_bucket"].values())))
    say()

    # ---- replay: every logged embedding against the print as it is NOW
    rep = []
    for r in rows:
        if r.get("barge") or r.get("ora_speaking") or not r.get("emb"):
            continue
        try:
            e = emb_from_b64(r["emb"])
        except Exception:
            continue
        secs = float(r.get("secs") or 0.0)
        rep.append((r, vb.bucket(secs), bank.score(e, config.SPEAKER_TOPK), secs))
    if not rep:
        say("REPLAY: no logged embeddings yet (rows before A13 S0 carry scores only). Talk to ORA and run this again.")
        _write(a.out, lines)
        return 0
    say(f"REPLAY ({len(rep)} lines with embeddings, ORA silent) against the print as it is now:")
    say(f"  {'length':<7} {'lines':>5}  {'p10':>5} {'median':>6}  " + "  ".join(f"bar{n:+.2f}" for n in NUDGES))
    sugg = {}
    for b in vb.BUCKETS:
        x = np.array([s for _, bb, s, _ in rep if bb == b], dtype=np.float32)
        if not len(x):
            say(f"  {b:<7} {0:>5}")
            continue
        cols = "  ".join(f"{pct(float(np.mean(x >= bars.get(b, 0.4) + n))):>8}" for n in NUDGES)
        say(f"  {b:<7} {len(x):>5}  {np.percentile(x, 10):5.2f} {np.median(x):6.2f}  {cols}")
        if len(x) >= 8:
            want = float(np.percentile(x, 100 * (1 - TARGET)))
            sugg[b] = round(max(vb.FLOORS[b], min(bars.get(b, 0.4), want)), 3)
    say()
    by_day = defaultdict(lambda: [0, 0])
    for r, b, s, _ in rep:
        d = (r.get("t") or "")[:10]
        by_day[d][0] += 1
        by_day[d][1] += int(s >= bars.get(b, 0.4))
    say("REPLAY by day: " + " · ".join(f"{d} {pct(ok / n)} of {n}" for d, (n, ok) in sorted(by_day.items())))
    say()
    if sugg:
        lower = {b: v for b, v in sugg.items() if v < bars.get(b, 0) - 0.005}
        if lower:
            say("SUGGESTION: to take ≥ 95 % of your lines, lower " + ", ".join(f"{b} {bars[b]:.2f} → {v:.2f}" for b, v in lower.items())
                + f"  (never under the stranger floors {vb.FLOORS}).")
            worst = min(v - bars[b] for b, v in lower.items())
            say(f"  Quickest: Tune › Advanced › nudge the bars {worst:+.2f} — or redo the round for that length first.")
        else:
            say("SUGGESTION: the bars already take ≥ 95 % of your lines in every length with enough data — leave them.")
    else:
        say("SUGGESTION: not enough lines per length yet (need 8+) — run again after more talking.")
    _write(a.out, lines)
    return 0


def _write(path, lines):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n(saved to {path})")
    except OSError as exc:
        print(f"\n(couldn't save the report: {exc})")


if __name__ == "__main__":
    sys.exit(main())
