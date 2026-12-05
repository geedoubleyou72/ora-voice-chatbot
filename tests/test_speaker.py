"""Speaker gate (A3 + A13) logic checks — no model, no GPU. Run: python tests/test_speaker.py
(per-mic banks, scoring and enrollment v2: tests/test_voicebank.py)"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

from ora import config  # noqa: E402
from ora.speaker import ENROLL_LINES, ENROLL_ROUNDS, Speaker, cosine, normalize  # noqa: E402

FAILS = 0


def ok(cond, msg):
    global FAILS
    print(("  ok   " if cond else "  FAIL ") + msg)
    FAILS += 0 if cond else 1


rng = np.random.default_rng(7)
print("speaker")
a = rng.normal(size=192)
ok(abs(cosine(a, a) - 1) < 1e-6, "cosine(a, a) = 1")
ok(abs(cosine(a, -a) + 1) < 1e-6, "cosine(a, -a) = -1")
ok(abs(np.linalg.norm(normalize(a)) - 1) < 1e-6, "normalize → unit length")
ok(len(ENROLL_ROUNDS) == 5 and [len(r["lines"]) for r in ENROLL_ROUNDS] == [6, 6, 6, 6, 6], "enrollment v2: 4 × 6 lines + 6 words")
ok(len(ENROLL_LINES) == 30 and len(set(ENROLL_LINES)) == 30, "30 distinct lines")
ok(all(len(ln.split()) >= 7 for r in ENROLL_ROUNDS[:4] for ln in r["lines"]), "read lines are long enough (≥ 7 words ≈ 2 s)")
ok(all(len(w.split()) == 1 for w in ENROLL_ROUNDS[4]["lines"]) and ENROLL_ROUNDS[4].get("short"), "short round = single words")

me = normalize(rng.normal(size=192))
with tempfile.TemporaryDirectory() as d:
    config.MEMORY_DIR = d
    s = Speaker()
    ok(not s.load_profile() and s.profile is None and not s.enrolled(), "nothing on disk → not enrolled")
    np.savez(Speaker.path(), emb=me.astype(np.float32), meta=np.array(json.dumps({"n": 5, "quality": "good", "created": "2026-09-22"})))
    s2 = Speaker()
    ok(s2.load_profile() and s2.profile["n"] == 5 and abs(cosine(s2.profile["emb"], me) - 1) < 1e-5, "old voiceprint.npz loads as the legacy print")
    ok(not s2.active(), "gate inactive until the model is loaded")
    s2.model = object()
    config.SPEAKER_ONLY_ME = True
    ok(s2.active(), "model + voiceprint + only-me → gate active")
    config.SPEAKER_ONLY_ME = False
    ok(not s2.active(), "only-me off → gate inactive")
    s2.profile = None
    ok(not s2.enrolled() and not s2.shadow_ready(), "profile = None clears every print")
    s2.load_profile()
    ok(s2.delete_profile() == "old print" and not Speaker.path().exists() and s2.profile is None, "delete removes the old print")
    open(Speaker.path(), "wb").write(b"junk")
    ok(not Speaker().load_profile(), "corrupt voiceprint → ignored, no crash")
print(f"{'PASS' if not FAILS else 'FAIL'} — {FAILS} failure(s)")
sys.exit(1 if FAILS else 0)
