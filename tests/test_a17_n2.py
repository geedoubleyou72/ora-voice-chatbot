"""
A17 N2 — Smart Turn decides the end of turn (SMART_TURN = "on") — `python tests/test_a17_n2.py`.

Fake Silero (loud frame = speech) + fake scorer (p per call, immediate or deferred).
Frames are 32 ms: VAD_STOP_MS 200 → 6 frames, VAD_SILENCE_MS 350 → 10 frames,
RESCORE 600 → 19 frames, MAX_WAIT 1200 → 38 frames.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ora import config, smartturn  # noqa: E402
from ora import vad as vadmod  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class Loop:
    def call_soon_threadsafe(self, fn, *a): fn(*a)


class Sil:
    def prob(self, f): return 0.9 if float(np.abs(f).max()) > 0.01 else 0.0
    def reset(self): pass
    def fork(self): return self


class Ev:
    def __init__(self, on=True): self.on = on
    def is_set(self): return self.on


class Scorer:
    """ps = p for each call in order (last repeats). defer = hold results until release()."""
    def __init__(self, ps=(0.8,), defer=False, failed=None, ready=True):
        self.ps, self.defer, self.pending, self.calls = list(ps), defer, [], 0
        self.failed, self.ready = failed, Ev(ready)

    def submit(self, audio, done):
        p = self.ps[min(self.calls, len(self.ps) - 1)]
        self.calls += 1
        if self.failed:
            done(None, None, self.failed); return
        if self.defer:
            self.pending.append((done, p))
        else:
            done(p, 3.0, None)

    def release(self):
        for d, p in self.pending:
            d(p, 3.0, None)
        self.pending = []


SPEECH = (np.ones(512) * 3000).astype(np.int16)
QUIET = np.zeros(512, np.int16)
_orig = smartturn.shadow


def worker(scorer, speaking=None):
    smartturn.shadow = lambda: scorer
    rows, utts = [], []
    w = vadmod.VadWorker(Loop(), Sil(), lambda n: None, utts.append, None, speaking=speaking)
    w._pauses.write = rows.append
    return w, rows, utts


def feed(w, frame, n):
    for _ in range(n):
        w._frame(frame)


def until_end(w, utts, limit=80):
    """Feed silence until the turn ends → frames of silence it took (None if never)."""
    n0 = len(utts)
    for i in range(1, limit + 1):
        w._frame(QUIET)
        if len(utts) > n0:
            return i
    return None


config.SMART_TURN = "on"
config.VAD_SILENCE_MS = 350
config.VAD_STOP_MS = 200
config.VAD_MIN_SPEECH_MS = 200
config.SMART_TURN_THRESHOLD = 0.5
config.SMART_TURN_RESCORE_MS = 600
config.SMART_TURN_MAX_WAIT_MS = 1200
config.SMART_TURN_RESUME_MS = 2000

try:
    print("done → ends at 200 ms (sooner than the 350 ms rule)")
    s = Scorer([0.9])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20)
    n = until_end(w, utts)
    ok(n == 6, f"ended after 6 silent frames = 192 ms ({n})")
    feed(w, QUIET, 70)
    ok(len(rows) == 1 and rows[0]["decided"] == "smart" and rows[0]["end_ms"] == 192 and rows[0]["mode"] == "on"
       and rows[0]["outcome"] == "ended" and rows[0]["resumed"] is False, f"row: decided smart, end_ms 192 ({rows[0] if rows else None})")
    ok("ON: ended at 192 ms by Smart Turn" in smartturn.describe(rows[0]) and "said end" in smartturn.describe(rows[0]),
       "app.log line says Smart Turn ended it")
    ok(utts[0].size == 20 * 512 + int(16000 * 0.08), "posted audio: speech + 80 ms trailing silence (same trim)")

    print("not done → waits past 350 ms; he goes on → one utterance")
    s = Scorer([0.1, 0.9])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20); feed(w, QUIET, 15)            # 480 ms pause: rule would have ended it at 350
    ok(not utts, "no end at 350 ms while Smart Turn says wait")
    feed(w, SPEECH, 15)
    ok(not utts and rows and rows[0]["outcome"] == "continued" and rows[0]["gap_ms"] == 480, "he went on → same utterance (row: continued, gap 480)")
    n = until_end(w, utts)
    ok(n == 6 and len(utts) == 1, f"second pause: p 0.9 → ends at 192 ms, one turn with both parts ({n})")
    ok(utts[0].size == (20 + 15 + 15) * 512 + int(16000 * 0.08), "posted audio holds both pieces + the pause")

    print("not done, then the second look says done (600 ms)")
    s = Scorer([0.2, 0.7])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20)
    n = until_end(w, utts)
    ok(n == 19 and s.calls == 2, f"ended at the re-score, 19 frames ≈ 608 ms ({n}, {s.calls} scores)")
    feed(w, QUIET, 70)
    ok(rows[0]["decided"] == "rescore" and rows[0]["p"] == 0.2 and rows[0]["p2"] == 0.7 and rows[0]["rescore_at_ms"] == 600,
       f"row: p 0.2, p2 0.7, decided rescore ({ {k: rows[0].get(k) for k in ('p', 'p2', 'decided')} })")

    print("never sure → max wait ends it (1200 ms)")
    s = Scorer([0.1, 0.2])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20)
    n = until_end(w, utts)
    ok(n == 38 and s.calls == 2, f"ended at max wait, 38 frames ≈ 1216 ms ({n})")
    feed(w, QUIET, 70)
    ok(rows[0]["decided"] == "max_wait", "row: decided max_wait")
    config.SMART_TURN_MAX_WAIT_MS = 2000
    s = Scorer([0.1, 0.2]); w, rows, utts = worker(s); feed(w, SPEECH, 20)
    ok(until_end(w, utts) == 62, "max wait follows the Tune value (2000 → 62 frames)")
    config.SMART_TURN_MAX_WAIT_MS = 1200

    print("score late → waits for it (bounded by max wait)")
    s = Scorer([0.9], defer=True)
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20); feed(w, QUIET, 14)
    ok(not utts, "no score yet at 448 ms → still listening (no early cut)")
    s.release()
    feed(w, QUIET, 1)
    ok(len(utts) == 1, "score lands (p 0.9) → ends on the next frame")
    s = Scorer([0.9], defer=True)
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20)
    ok(until_end(w, utts) == 38 and s.calls == 1, "score never lands → max wait ends it (no rescore without a first score)")

    print("scorer failed / loading / ORA speaking → the silence rule")
    for name, sc in (("failed", Scorer(failed="FileNotFoundError: no model")), ("loading", Scorer(ready=False))):
        w, rows, utts = worker(sc)
        feed(w, SPEECH, 20)
        ok(until_end(w, utts) == 10, f"{name} → ends at the 350 ms rule (10 frames)")
    s = Scorer([0.1])
    w, rows, utts = worker(s, speaking=lambda: True)
    feed(w, SPEECH, 20)
    ok(until_end(w, utts) == 10, "ORA speaking (barge-in path) → silence rule, never waits on Smart Turn")
    feed(w, QUIET, 70)
    ok(rows and "decided" not in rows[0] and rows[0]["ora_speaking"] is True, "…row logged as shadow (no decided)")
    s = Scorer(failed="RuntimeError: boom", defer=False)
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20)
    ok(until_end(w, utts) == 10, "error from the first score → silence rule")

    print("shadow / off unchanged")
    for m in ("shadow", "off"):
        config.SMART_TURN = m
        s = Scorer([0.1])
        w, rows, utts = worker(s if m == "shadow" else None)
        feed(w, SPEECH, 20)
        ok(until_end(w, utts) == 10, f"{m} → 350 ms rule even when Smart Turn says wait")
    config.SMART_TURN = "on"

    print("short blips / reset / max length")
    s = Scorer([0.1])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 4)
    ok(until_end(w, utts, 40) is None and s.calls == 0 and not w.in_speech, "blip < min speech: dropped by the rule, never scored")
    feed(w, SPEECH, 20); feed(w, QUIET, 8)
    w._reset_state()
    ok(w._dec is None and not utts, "reset clears the live decision")
    config.VAD_MAX_UTTERANCE_S = 1
    s = Scorer([0.1]); w, rows, utts = worker(s)
    feed(w, SPEECH, 10); feed(w, QUIET, 12); feed(w, SPEECH, 10)
    ok(len(utts) == 1, "30 s cap still ends a long utterance while Smart Turn waits")
    config.VAD_MAX_UTTERANCE_S = 30

    print("mid-thought cut still watched")
    s = Scorer([0.9])
    w, rows, utts = worker(s)
    feed(w, SPEECH, 20); until_end(w, utts); feed(w, QUIET, 10); feed(w, SPEECH, 3)
    ok(rows and rows[0]["resumed"] is True and rows[0]["decided"] == "smart", "he talks again within 2 s → logged as a cut on an ON row")

    print("settings / config")
    src = (ROOT / "ora" / "settings.py").read_text(encoding="utf-8")
    ok('choices=["off", "shadow", "on"]' in src and '"smart_turn_max_wait_ms"' in src and '"smart_turn_rescore_ms"' in src
       and '"smart_turn_threshold"' in src, "Tune › Ears: mode on + max wait + second look + confidence rows")
    import importlib
    cfg = (ROOT / "ora" / "config.py").read_text(encoding="utf-8")
    ok('SMART_TURN = "on"' in cfg and "SMART_TURN_MAX_WAIT_MS = 1200" in cfg and "SMART_TURN_RESCORE_MS = 600" in cfg,
       "defaults: on, max wait 1200, second look 600")
    demo = (ROOT / "static" / "demo.js").read_text(encoding="utf-8")
    ok("F('smart_turn', 'choice'" in demo and "smart_turn_max_wait_ms: 1200" in demo, "demo mirrors the rows")
finally:
    smartturn.shadow = _orig

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
