"""
A17 headless tests — run with `python tests/test_a17.py`.

N0: Smart Turn shadow — the pause log (continued / ended / mid-thought cut /
max length / dropped), row only once both score and outcome are in (either
order), off = no rows, the silence rule still decides (same utterances, same
audio), the 8 s front-padded window, model file pick, describe() lines, and
— when models/smart-turn + transformers are present — a real score.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ora import config, smartturn   # noqa: E402
from ora import vad as vadmod        # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class Loop:
    def call_soon_threadsafe(self, fn, *a):
        fn(*a)


class Sil:
    """Speech when the frame isn't silent."""
    def prob(self, f): return 0.9 if float(np.abs(f).max()) > 0.01 else 0.0
    def reset(self): pass
    def fork(self): return self


class Scorer:
    def __init__(self, p=0.8, defer=False):
        self.p, self.defer, self.pending, self.calls = p, defer, [], 0
        self.lens = []
    def submit(self, audio, done):
        self.calls += 1
        self.lens.append(len(audio))
        if self.defer:
            self.pending.append(done)
        else:
            done(self.p, 3.0, None)
    def release(self):
        for d in self.pending:
            d(self.p, 3.0, None)
        self.pending = []


SPEECH = (np.ones(512) * 3000).astype(np.int16)
QUIET = np.zeros(512, np.int16)


def worker(scorer, speaking=None):
    smartturn.shadow = lambda: scorer          # noqa: patched per test
    rows, utts = [], []
    w = vadmod.VadWorker(Loop(), Sil(), lambda n: None, utts.append, None, speaking=speaking)
    w._pauses.write = rows.append
    return w, rows, utts


def feed(w, frame, n):
    for _ in range(n):
        w._frame(frame)


_orig_shadow = smartturn.shadow
config.VAD_SILENCE_MS = 400        # rule: 12 frames
config.VAD_STOP_MS = 200           # pause: 6 frames
config.VAD_MIN_SPEECH_MS = 200
config.SMART_TURN_RESUME_MS = 2000
config.SMART_TURN_THRESHOLD = 0.5
config.SMART_TURN = "shadow"       # N0 behaviour (N2 "on" is covered by test_a17_n2.py)

print("pause continued, then real end (he stays quiet)")
s = Scorer(p=0.8)
w, rows, utts = worker(s)
feed(w, SPEECH, 20); feed(w, QUIET, 8); feed(w, SPEECH, 10); feed(w, QUIET, 12)
ok(len(utts) == 1, "silence rule still ends the turn once")
ok(len(rows) == 1 and rows[0]["outcome"] == "continued" and rows[0]["gap_ms"] == 256, "pause he talked through → continued, gap 256 ms")
ok(rows[0]["would"] == "end" and rows[0]["p"] == 0.8 and rows[0]["at_ms"] == 200 and rows[0]["rule_ms"] == 400, "row carries p, would, at/rule ms")
feed(w, QUIET, 60)
ok(len(rows) == 1, "ended row waits out the 2 s window")
feed(w, QUIET, 5)
ok(len(rows) == 2 and rows[1]["outcome"] == "ended" and rows[1]["resumed"] is False, "2 s of quiet → ended, resumed False")
ok(s.calls == 2, "one score per pause")
ok("fno" not in rows[1] and "_scored" not in rows[1], "no internals in the row")

print("mid-thought cut (he talks again inside 2 s)")
s = Scorer(p=0.2)
w, rows, utts = worker(s)
feed(w, SPEECH, 20); feed(w, QUIET, 12)
ok(len(utts) == 1 and not rows, "turn ended, row pending")
feed(w, QUIET, 20); feed(w, SPEECH, 3)
ok(len(rows) == 1 and rows[0]["resumed"] is True and rows[0]["would"] == "wait", "resumed → cut logged, Smart Turn said wait")
ok(rows[0]["resume_ms"] == 20 * 32, f"resume_ms = time from end to his next speech ({rows[0].get('resume_ms')})")
ok("cut mid-thought" in smartturn.describe(rows[0]), "describe() names the cut")

print("score arrives after the outcome (and before)")
s = Scorer(p=0.6, defer=True)
w, rows, utts = worker(s)
feed(w, SPEECH, 20); feed(w, QUIET, 8); feed(w, SPEECH, 4)
ok(not rows, "outcome known, score not yet → no row")
s.release()
ok(len(rows) == 1 and rows[0]["p"] == 0.6, "row written when the score lands")
feed(w, QUIET, 6)
s.release()                               # score lands first this time
ok(len(rows) == 1, "score in, outcome open → no row")
feed(w, SPEECH, 2)
ok(len(rows) == 2 and rows[1]["outcome"] == "continued", "then the outcome writes it")

print("dropped / max length / reset / ORA speaking")
s = Scorer()
w, rows, utts = worker(s, speaking=lambda: True)
feed(w, SPEECH, 4); feed(w, QUIET, 12)
ok(not utts and not rows and s.calls == 0, "blip shorter than min speech → not scored, not posted")
config.VAD_MAX_UTTERANCE_S = 1                # 31 frames
feed(w, SPEECH, 10); feed(w, QUIET, 7); feed(w, SPEECH, 30)
config.VAD_MAX_UTTERANCE_S = 30
ok(len(utts) == 1, "30 s cap still ends it")
ok([r["outcome"] for r in rows] == ["continued"], "first pause continued")
ok(all(r["ora_speaking"] is True for r in rows), "ora_speaking recorded")
feed(w, SPEECH, 10); feed(w, QUIET, 7)
w._reset_state()
ok(rows[-1]["outcome"] == "reset", "reset closes an open pause")

print("silence rule shorter than the pause point")
config.VAD_SILENCE_MS = 150
s = Scorer()
w, rows, utts = worker(s)
feed(w, SPEECH, 20); feed(w, QUIET, 5); feed(w, QUIET, 70)
ok(len(utts) == 1 and len(rows) == 1 and rows[0]["outcome"] == "ended", "scored at the end instead")
config.VAD_SILENCE_MS = 400

print("off")
w, rows, utts = worker(None)
feed(w, SPEECH, 20); feed(w, QUIET, 8); feed(w, SPEECH, 10); feed(w, QUIET, 80)
ok(len(utts) == 1 and not rows, "SMART_TURN off → same turn, no rows")

print("same audio as before A17")
s = Scorer()
w, rows, utts = worker(s)
feed(w, SPEECH, 20); feed(w, QUIET, 12)
w2, _, utts2 = worker(None)
feed(w2, SPEECH, 20); feed(w2, QUIET, 12)
ok(utts[0].size == utts2[0].size and np.array_equal(utts[0], utts2[0]), "posted utterance identical with/without shadow")
ok(utts[0].size == 20 * 512 + int(16000 * 0.08), "trailing silence trimmed to 80 ms as before")
ok(s.lens[0] == (20 + 6) * 512, "scored audio = preroll + speech + 192 ms of silence")

smartturn.shadow = _orig_shadow

print("window / mode / model pick / describe")
a = np.ones(16000, np.float32)
wv = smartturn.window(a)
ok(wv.size == 128000 and wv[0] == 0 and wv[-1] == 1 and wv[-16000:].sum() == 16000, "short clip → zeros in front, 8 s")
b = np.arange(200000, dtype=np.float32)
ok(np.array_equal(smartturn.window(b), b[-128000:]), "long clip → last 8 s")
for m, want in (("shadow", "shadow"), ("on", "on"), ("off", "off"), ("bogus", "off"), (None, "off")):
    config.SMART_TURN = m
    ok(smartturn.mode() == want, f"mode {m!r} → {want}")
config.SMART_TURN = "off"
ok(smartturn.shadow() is None, "shadow() is None when off")
config.SMART_TURN = "shadow"
with tempfile.TemporaryDirectory() as d:
    old = smartturn.MODEL_DIR
    smartturn.MODEL_DIR = Path(d)
    ok(smartturn.model_path() is None, "no file → None")
    for n in ("smart-turn-v3.0.onnx", "smart-turn-v3.2-gpu.onnx", "smart-turn-v3.2-cpu.onnx", "smart-turn-v3.1-cpu.onnx"):
        (Path(d) / n).write_bytes(b"x")
    ok(smartturn.model_path().name == "smart-turn-v3.2-cpu.onnx", "picks the newest CPU build")
    smartturn.MODEL_DIR = old
r = {"p": None, "err": "FileNotFoundError: x", "at_ms": 200, "utt_ms": 1200, "outcome": "continued", "gap_ms": 300}
ok(smartturn.describe(r).startswith("smart turn: no score (FileNotFoundError"), "describe() without a score")
st = smartturn.ShadowScorer(smartturn.SmartTurn(Path("/nonexistent.onnx")))
st.start(); st.ready.wait(30)
got = []
st.submit(np.zeros(100, np.float32), lambda p, ms, e: got.append((p, e)))
ok(st.failed and got and got[0][0] is None and got[0][1], "load failure → scorer off, every pause gets 'no score'")
st.stop()

print("settings / config")
from ora import settings  # noqa: E402
ok(config.VAD_STOP_MS == 200 and config.SMART_TURN_MAX_WAIT_MS == 1200, "config defaults (N2: max wait 1200)")
src = (ROOT / "ora" / "settings.py").read_text(encoding="utf-8")
ok('"smart_turn":' in src and 'attr="SMART_TURN"' in src, "Tune › Ears row registered")

print("real model (optional)")
path = smartturn.model_path()
try:
    import onnxruntime  # noqa: F401
    import transformers  # noqa: F401
    have = path is not None
except Exception:
    have = False
if not have:
    print("  skip  no models/smart-turn/*.onnx or transformers here")
else:
    m = smartturn.SmartTurn(path)
    ms = m.load()
    rng = np.random.default_rng(1)
    p, t = m.score((rng.standard_normal(32000) * 0.05).astype(np.float32))
    ok(0.0 <= p <= 1.0, f"p in 0..1 ({p:.3f}, {t:.1f} ms, load {ms:.0f} ms)")
    ok(m.features(np.zeros(1000, np.float32)).shape == (1, 80, 800), "features (1, 80, 800)")

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
