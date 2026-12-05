"""A13 S0 — shadow scoring + embedding log. Run: PYTHONPATH=$HOME/stubs python3 tests/test_a13_s0.py"""
import asyncio, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from ora import config, speaker, log as logmod

fails = 0
def ok(c, m):
    global fails
    print(("PASS " if c else "FAIL ") + m); fails += 0 if c else 1

rng = np.random.default_rng(1)
me = speaker.normalize(rng.normal(size=192))

# embedding round trip
e = speaker.normalize(me + 0.01 * rng.normal(size=192))
b = speaker.emb_b64(e)
ok(len(b) <= 520, f"embedding is compact ({len(b)} chars)")
ok(abs(speaker.cosine(speaker.emb_from_b64(b), e) - 1) < 1e-3, "float16 round trip keeps the vector")

class FakeSpk(speaker.Speaker):
    def __init__(self):
        super().__init__(); self.model = object(); self.profile = {"emb": me}
    async def embed(self, audio): return speaker.normalize(me + 0.3 * rng.normal(size=192))

s = FakeSpk()
config.SPEAKER_ONLY_ME = False; config.SPEAKER_SHADOW = True
ok(s.shadow_ready() and not s.active(), "Only me off + print → shadow, not gate")
config.SPEAKER_ONLY_ME = True
ok(not s.shadow_ready() and s.active(), "Only me on → gate, not shadow")
config.SPEAKER_ONLY_ME = False; config.SPEAKER_SHADOW = False
ok(not s.shadow_ready(), "SPEAKER_SHADOW off → nothing")
config.SPEAKER_SHADOW = True
s.profile = None; ok(not s.shadow_ready(), "no print → nothing"); s.profile = {"emb": me}

audio = np.zeros(int(config.SAMPLE_RATE * 1.2), dtype=np.float32)
config.AUDIO_INPUT_LABEL = "Microphone (AT2020USB+)"
r = asyncio.run(s.check(audio, ora_speaking=False))
ok("emb" not in r and r["mic"] == "Microphone (AT2020USB+)" and r["secs"] == 1.2, f"plain check: no emb, mic tagged {r}")
r = asyncio.run(s.check(audio, ora_speaking=False, want_emb=True))
ok(isinstance(r.get("emb"), str), "want_emb adds the embedding")

# session wiring
rows = []
logmod_jsonl = logmod.jsonl
logmod.jsonl = lambda name, rec: rows.append((name, rec))
from ora.sess import voice_gate
voice_gate.logmod.jsonl = logmod.jsonl
from ora import session as sess_mod
S = sess_mod.Session.__new__(sess_mod.Session)
fired = []
S.last_activity = 0; S.enroll = None; S.turn = None
S._greeting_active = lambda: False
S.working = lambda: False
S._spk = lambda: s
S.ora_speaking = lambda: False
async def fake_start(**kw): fired.append(("turn", kw.get("audio") is not None))
S.start_turn = fake_start
loop = asyncio.new_event_loop()
S._fire = lambda coro: fired.append(("task", loop.run_until_complete(coro)))
S._on_utterance(audio)
ok([f[0] for f in fired].count("task") == 2 and ("turn", True) in fired, f"shadow score + turn both fired: {fired}")
ok(any(n == "speaker" and r.get("shadow") and r.get("emb") for n, r in rows), "speaker.jsonl row: shadow + emb")
ok(not any("type" in r for n, r in rows), "nothing sent to the UI in shadow mode")

# gate path: emb logged, never sent to the UI
sent = []
async def send_json(m): sent.append(m)
S.send_json = send_json; S._verified_at = 0.0; S._barge_at = 0.0
async def heard(*a): return False
S._heard_over_ora = heard
config.SPEAKER_ONLY_ME = True; rows.clear(); fired.clear()
S._on_utterance(audio)
ok(rows and rows[-1][1].get("emb") and not rows[-1][1].get("shadow"), "gated row logs emb")
ok(sent and "emb" not in sent[-1], "UI message carries no embedding")
config.SPEAKER_ONLY_ME = False

# a failing embed never blocks the turn
class Broken(FakeSpk):
    async def embed(self, audio): raise RuntimeError("cuda gone")
S._spk = lambda: Broken(); fired.clear()
S._on_utterance(audio)
ok(("turn", True) in fired, f"broken embed → turn still runs: {fired}")

loop.close()
print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}"); sys.exit(1 if fails else 0)
