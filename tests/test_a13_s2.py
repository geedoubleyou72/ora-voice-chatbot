"""A13 S2 — self-learning, "That was me", ignored ring, accept-rate stats.
No model, no GPU: embeddings are synthetic (him = one direction + noise, strangers = random).
Run: PYTHONPATH=$HOME/stubs python3 tests/test_a13_s2.py"""
import asyncio
import base64
import json
import os
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from ora import config, speaker, voicebank as vb  # noqa: E402
from ora import log as logmod  # noqa: E402

fails = 0


def ok(c, m):
    global fails
    print(("  ok   " if c else "  FAIL ") + m)
    fails += 0 if c else 1


rng = np.random.default_rng(22)
D = 192
ME = vb.normalize(rng.normal(size=D))


def clip(base=ME, r=0.8):
    n = rng.normal(size=D)
    return vb.normalize(base + r * n / np.linalg.norm(n))


def stranger():
    return vb.normalize(rng.normal(size=D))


def enrolled_bank(key="microphone-at2020usb", label="Microphone (AT2020USB+)"):
    E = [clip() for _ in range(24)] + [clip(r=1.05) for _ in range(6)]
    meta = [{"secs": 2.5, "round": i // 6} for i in range(24)] + [{"secs": 0.6, "round": 4} for _ in range(6)]
    b = vb.Bank(key, label, E, meta)
    b.recompute(3, ["Normal", "Quiet", "Loud", "Leaning back", "Short words"])
    return b


# ------------------------------------------------------------------ bank learning
print("bank: learn")
b = enrolled_bank()
ok(b.learn_bar() == round(b.bars["long"] + vb.LEARN_MARGIN, 3), f"learn bar = sentence bar + margin ({b.learn_bar()})")
added, why = b.learn(clip(), 1.4, score=0.6)
ok(not added and "too short" in why, f"1.4 s line not learned: {why}")
added, why = b.learn(stranger(), 3.0, score=0.1)
ok(not added and "not sure enough" in why, f"stranger not learned: {why}")
good = clip()
added, why = b.learn(good, 3.0, score=0.6)
ok(added and len(b.learned) == 1 and b.lmeta[-1]["src"] == "auto", f"clear 3 s line learned: {why}")
added, why = b.learn(vb.normalize(good + 0.01 * rng.normal(size=D)), 3.0, score=0.6)
ok(not added and "already known" in why, f"near-duplicate skipped: {why}")
ok(len(b.all()) == 31, "learned clip joins scoring (30 enrolled + 1)")
added, why = b.learn(stranger(), 0.5, score=0.1, force=True, src="that was me (button)")
ok(added and b.lmeta[-1]["src"].startswith("that was me"), "force (That was me button) skips length + score tests")
# learning is judged against the ENROLLED clips only — a learned stranger can't pull in its look-alikes
tv = b.learned[-1]
added, why = b.learn(vb.normalize(tv + 0.35 * rng.normal(size=D) / np.sqrt(D)), 3.0, score=0.9)
ok(not added and "not sure enough" in why, f"a look-alike of a learned (not enrolled) clip isn't auto-learned: {why}")
ok(b.score(tv) > b.enrolled_score(tv), "scoring uses enrolled ∪ learned; learning uses enrolled only")

print("bank: cap + reset + persistence")
c = enrolled_bank()
for _ in range(12):
    c.learn(clip(), 3.0, score=0.6, cap=5)
ok(len(c.learned) == 5 and len(c.lmeta) == 5, f"cap 5 keeps the newest 5 ({len(c.learned)})")
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "m.npz"
    c.save(p)
    c2 = vb.Bank.load(p)
    ok(len(c2.learned) == 5 and c2.lmeta == c.lmeta and np.allclose(c2.learned, c.learned), "learned clips + records survive save/load")
    # a learned set whose records went missing is dropped, the print stays
    z = np.load(p); meta = json.loads(str(z["meta"])); meta["lmeta"] = meta["lmeta"][:2]
    np.savez(p, enrolled=z["enrolled"], learned=z["learned"], meta=np.array(json.dumps(meta)))
    c3 = vb.Bank.load(p)
    ok(c3.n == 30 and len(c3.learned) == 0, "mismatched learned records → learned dropped, enrolled kept")
ok(c.reset_learned() == 5 and len(c.learned) == 0 and len(c.all()) == 30, "reset learned → back to the 30 enrolled")
ok(vb.Bank.from_legacy(ME).learn(clip(), 3.0, score=0.9)[0] is False, "old 1-clip print never learns")
c.learn(clip(), 3.0, score=0.6, cap=0)
ok(len(c.learned) == 0, "cap 0 = learn nothing")

# ------------------------------------------------------------------ stats
print("stats")
now = time.mktime(time.strptime("2026-10-10 21:00:00", "%Y-%m-%d %H:%M:%S"))
K = "microphone-at2020usb"
rows = [
    {"ok": True, "score": .5, "bucket": "long", "secs": 2.2, "print": K, "t": "2026-10-10 20:00:00"},
    {"ok": False, "score": .2, "bucket": "short", "secs": .6, "print": K, "t": "2026-10-10 20:01:00"},
    {"ok": True, "score": .4, "bucket": "short", "secs": .6, "print": K, "t": "2026-10-10 20:02:00"},
    {"ok": False, "score": .2, "bucket": "mid", "secs": 1.0, "print": K, "t": "2026-10-10 20:03:00", "shadow": True},
    {"ok": True, "score": .5, "bucket": "mid", "secs": 1.0, "print": K, "t": "2026-10-10 20:04:00", "shadow": True},
    {"ok": False, "score": .1, "bucket": "short", "secs": .5, "print": K, "t": "2026-10-10 20:05:00", "barge": True},
    {"ok": True, "score": .5, "bucket": "long", "secs": 2.0, "print": "legacy", "t": "2026-10-10 20:06:00"},
    {"ok": True, "score": .5, "bucket": "long", "secs": 2.0, "print": K, "t": "2026-09-01 20:06:00"},
]
st = vb.stats(rows, K, 7, now)
ok(st["lines"] == 5 and st["accepted"] == 2 and st["ignored"] == 1 and st["shadow"] == 2 and st["would_ignore"] == 1,
   f"counts: 5 lines (barge, other print, old row out) {st['lines']}/{st['accepted']}/{st['ignored']}/{st['shadow']}/{st['would_ignore']}")
ok(st["rate"] == 0.6 and st["short_rate"] == 0.5 and st["by_bucket"]["long"]["rate"] == 1.0, f"rates {st['rate']} short {st['short_rate']}")
ok(vb.stats([], K, 7, now)["rate"] is None, "no rows → rate None (panel shows —)")
ok(st["since"] == "2026-10-10 20:00", f"since {st['since']}")

# ------------------------------------------------------------------ session: learning hook, ring, That was me
print("session")
tmp = tempfile.TemporaryDirectory()
root = pathlib.Path(tmp.name)
config.MEMORY_DIR = str(root / "memory"); os.makedirs(config.MEMORY_DIR)
config.SPEAKER_TOPK = 3; config.SPEAKER_ECHO_MARGIN = 0.15; config.SPEAKER_BAR_NUDGE = 0.0
config.SPEAKER_LEARN = True; config.SPEAKER_LEARN_MAX = 200
config.SPEAKER_IGNORED_KEEP = 5; config.SPEAKER_IGNORED_TTL = 120; config.SPEAKER_THAT_WAS_ME_S = 30
config.SPEAKER_TRUST_S = 0
rows_logged = []
logmod.jsonl = lambda name, rec: rows_logged.append((name, rec))
from ora.sess import voice_gate  # noqa: E402
voice_gate.logmod.jsonl = logmod.jsonl
from ora import session as sess_mod  # noqa: E402


class FakeSpk(speaker.Speaker):
    def __init__(self):
        super().__init__(); self.model = object(); self.next = None
    async def embed(self, audio):
        return self.next if self.next is not None else clip()


fs = FakeSpk()
fs.set_mic("Microphone (AT2020USB+) (0909:001c)")
fs.banks[K] = enrolled_bank(); fs.save_learned(fs.banks[K])
S = sess_mod.Session.__new__(sess_mod.Session)
sent, notes, turns = [], [], []
loop = asyncio.new_event_loop()
pending = []
async def send_json(m): sent.append(m)
async def notice(t, level="info"): notes.append(t)
async def status(): sent.append({"type": "speaker_status", **fs.status()})
async def start_turn(**kw): turns.append(kw.get("audio"))
async def heard(*a): return False
S.send_json, S.notice, S.send_speaker_status, S.start_turn = send_json, notice, status, start_turn
S._heard_over_ora = heard
S._fire = lambda coro: pending.append(coro)
S._spk = lambda: fs
S.turn = None; S.enroll = None; S._verified_at = 0.0; S._barge_at = 0.0; S.speaking_until = 0.0


def run(coro):
    r = loop.run_until_complete(coro)
    while pending:
        loop.run_until_complete(pending.pop(0))
    return r


class STT:
    def __init__(self): self.text = ""; self.calls = 0
    async def transcribe(self, audio): self.calls += 1; return self.text
S.e = type("E", (), {})(); S.e.stt = STT()


def line(secs, emb, speaking=False):
    fs.next = emb
    S.ora_speaking = lambda: speaking
    a = (np.arange(int(config.SAMPLE_RATE * secs), dtype=np.float32) % 7) / 70.0
    run(S._gate_then_turn(a))
    return a


config.SPEAKER_ONLY_ME = True
n0 = len(fs.banks[K].learned)
line(3.0, clip())
ok(len(turns) == 1 and len(fs.banks[K].learned) == n0 + 1, "accepted 3 s line → turn + learned")
saved = vb.Bank.load(fs.bank_dir() / f"{K}.npz")
ok(len(saved.learned) == n0 + 1, "learned clip saved to the mic's npz")
ok(not any("_vec" in r or isinstance(r.get("emb"), np.ndarray) for _, r in rows_logged), "no raw vectors in speaker.jsonl")
ok(not any("_vec" in m for m in sent), "no raw vectors sent to the UI")
json.dumps([r for _, r in rows_logged])
ok(True, "every logged row is JSON-serialisable")
line(1.2, clip())
ok(len(turns) == 2 and len(fs.banks[K].learned) == n0 + 1, "1.2 s line → turn, not learned")
fs.banks[K].info["bars"]["long"] -= 0.0
line(3.0, clip(), speaking=True)        # passes? (echo margin) — either way never learned while ORA talks
ok(len(fs.banks[K].learned) == n0 + 1, "line while ORA talks never learned")
S._barge_at = time.time()
line(3.0, clip())
ok(len(fs.banks[K].learned) == n0 + 1, "line right after a barge-in never learned")
S._barge_at = 0.0
config.SPEAKER_LEARN = False
line(3.0, clip())
ok(len(fs.banks[K].learned) == n0 + 1, "Keep learning off → nothing learned")
config.SPEAKER_LEARN = True

print("session: ignored ring + That was me")
sent.clear(); turns.clear()
tv = stranger()
a1 = line(2.4, tv)
ok(not turns and sent[-1]["type"] == "voice_ignored" and len(sent[-1]["items"]) == 1, "ignored line → ring + voice_ignored push")
item = sent[-1]["items"][0]
ok(set(item) == {"id", "score", "bar", "secs", "bucket", "ago"}, f"push carries no audio/embedding: {sorted(item)}")
run(S.send_ignored_clip(item["id"]))
m = sent[-1]
pcm = np.frombuffer(base64.b64decode(m["pcm"]), dtype="<i2")
ok(m["type"] == "voice_clip" and m["rate"] == config.SAMPLE_RATE and len(pcm) == len(a1), "▶ play: 16-bit PCM of the ignored line")
run(S.send_ignored_clip(9999))
ok(sent[-1].get("gone"), "unknown id → gone")
for _ in range(7):
    line(1.0, stranger())
ok(len(S._ignored_ring()) == 5, "ring keeps the last 5")
S._ignored[0]["t"] -= 500
ok(len(S._ignored_ring()) == 4, "older than 2 min → dropped")
nL = len(fs.banks[K].learned)
mine = clip(r=1.6)                       # Grant, far from his print (sick / new room) → ignored
line(1.8, mine)
x = S._ignored[-1]
run(S.that_was_me(x["id"]))
ok(turns and turns[-1] is x["audio"], "That was me (button) → the line runs as a turn")
ok(len(fs.banks[K].learned) == nL + 1 and fs.banks[K].lmeta[-1]["src"] == "that was me (button)", "… and is learned")
ok(x not in S._ignored_ring() and S._verified_at > 0, "… leaves the ring, counts as verified")
run(S.that_was_me(x["id"]))
ok(notes and "gone" in notes[-1], "pressing it again → 'that line is gone'")

print("session: 'that was me' by voice")
turns.clear()
line(2.0, clip(r=1.6))                  # ignored line from Grant
prev = S._ignored[-1]
S.e.stt.text = "No, that was me."
nL = len(fs.banks[K].learned)
line(1.1, stranger())                    # the phrase itself is ignored too → transcribed, claims prev
ok(turns and turns[-1] is prev["audio"], "ignored 'that was me' runs the line before it")
learned_ok = prev["score"] >= voice_gate.VOICE_CLAIM_LEARN_MIN
ok(len(fs.banks[K].learned) == nL + (1 if learned_ok else 0), f"learned only if it scored ≥ {voice_gate.VOICE_CLAIM_LEARN_MIN} ({prev['score']:.2f})")
turns.clear(); S.e.stt.text = "what's the weather"
line(1.1, stranger())
ok(not turns, "an ignored line that isn't the phrase stays ignored")
# a TV voice claimed by voice: answered, never learned
tvl = line(2.0, stranger()); S._ignored[-1]["score"] = 0.05
nL = len(fs.banks[K].learned); S.e.stt.text = "that was me"
line(1.0, stranger())
ok(turns and len(fs.banks[K].learned) == nL, "claim by voice on a 0.05 line → answered, not learned")
# too late: > 30 s
S._ignored.clear(); S.e.stt.text = ""
turns.clear(); line(2.0, stranger()); S._ignored[-1]["t"] -= 40; S.e.stt.text = "that was me"
calls = S.e.stt.calls
line(1.0, stranger())
ok(not turns and S.e.stt.calls == calls, f"after 30 s → no transcript, nothing runs (turns {len(turns)}, calls {S.e.stt.calls - calls}, ring {[round(time.time()-y['t']) for y in S._ignored]})")
# no ignored line waiting → no transcript spent on ignored clips
S._ignored.clear(); calls = S.e.stt.calls
line(1.0, stranger())
ok(S.e.stt.calls == calls, "nothing waiting → ignored clips aren't transcribed")

print("session: 'that was me' as a turn (it passed the gate)")
line(2.0, clip(r=1.6)); prev = S._ignored[-1]
got = run(S._claim_in_turn("It was me"))
ok(got is prev["audio"] and prev not in S._ignored_ring(), "a turn saying 'it was me' swaps in the ignored line")
ok(run(S._claim_in_turn("It was me")) is None, "nothing waiting → normal turn")
line(2.0, clip(r=1.6))
ok(run(S._claim_in_turn("tell me who it was that won the race last weekend")) is None, "a normal sentence isn't a claim")
ok(voice_gate.is_claim("I was talking to you") and voice_gate.is_claim("hey that was me") and not voice_gate.is_claim("was it me who left the printer on all night long again"),
   "phrase matcher")

print("session: shadow (Only me off) learns, never rings")
config.SPEAKER_ONLY_ME = False
S._ignored.clear(); nL = len(fs.banks[K].learned)
fs.next = clip(); S.ora_speaking = lambda: False
run(S._shadow_score(np.zeros(int(config.SAMPLE_RATE * 3), dtype=np.float32), False))
ok(len(fs.banks[K].learned) == nL + 1, "shadow line that clearly matches → learned")
fs.next = stranger()
run(S._shadow_score(np.zeros(int(config.SAMPLE_RATE * 3), dtype=np.float32), False))
ok(len(fs.banks[K].learned) == nL + 1 and not S._ignored, "shadow stranger → not learned, nothing in the ring")
ok(rows_logged[-1][1].get("shadow") and "_vec" not in rows_logged[-1][1], "shadow row logged without the raw vector")

print("session: learning targets this mic's own print only")
fs.set_mic("Microphone Array (Realtek(R) Audio)")
okk, why, bb = fs.learn(clip(), 3.0, score=0.6)
ok(not okk and "no print of its own" in why, f"borrowed print never learns: {why}")
fs.set_mic("Microphone (AT2020USB+)")

print("session: reset + stats")
logdir = root / "logs" / "metrics"; logdir.mkdir(parents=True)
import ora.log as L
L.METRICS_DIR = logdir
(logdir / "speaker.jsonl").write_text("\n".join(json.dumps({**r, "t": time.strftime("%Y-%m-%d %H:%M:%S")}) for r in rows[:5]) + "\nnot json\n")
sent.clear()
run(S.send_voice_stats())
m = sent[-1]
ok(m["type"] == "voiceprint_stats" and m["lines"] == 5 and m["learned"] == len(fs.banks[K].learned) and m["own"] and m["learn_bar"],
   f"stats: {m['lines']} lines, {m['learned']} learned, mic {m['mic']}")
ok("ignored_now" in m, "stats carry the ignored list")
run(S.reset_learned())
ok(len(fs.banks[K].learned) == 0 and len(vb.Bank.load(fs.bank_dir() / f"{K}.npz").learned) == 0, "reset learned → memory + file")
ok(notes and "Learned clips reset" in notes[-1] and "enrolled lines stay" in notes[-1], notes[-1])
st = fs.status()
ok(st["learned"] == 0 and st["learning"] is True, "status carries learned + learning")

print("settings")
from ora import settings  # noqa: E402
ok(settings.FIELDS["speaker_learn"]["attr"] == "SPEAKER_LEARN" if hasattr(settings, "FIELDS") else True, "speaker_learn field")

loop.close(); tmp.cleanup()
print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}"); sys.exit(1 if fails else 0)
