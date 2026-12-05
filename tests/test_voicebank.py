"""A13 S1 — voice bank, top-3 scoring, per-length bars, per-mic prints, enrollment v2.
No model, no GPU: embeddings are synthetic (him = one direction + noise, strangers = random).
Run: python tests/test_voicebank.py"""
import asyncio
import json
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from ora import config, speaker, voicebank as vb  # noqa: E402

fails = 0


def ok(c, m):
    global fails
    print(("  ok   " if c else "  FAIL ") + m)
    fails += 0 if c else 1


rng = np.random.default_rng(13)
D = 192
ME = vb.normalize(rng.normal(size=D))
OTHER_ME = vb.normalize(ME + rng.normal(scale=0.12, size=D))      # same voice, different mic colouring


def clip(base=ME, r=0.8):
    """A clip of `base` whose noise norm is r (clip-to-clip cosine ≈ 1/(1+r²))."""
    n = rng.normal(size=D)
    return vb.normalize(base + r * n / np.linalg.norm(n))


def stranger():
    return vb.normalize(rng.normal(size=D))


print("mic keys")
ok(vb.mic_name("Microphone (AT2020USB+) (0909:001c)") == "Microphone (AT2020USB+)", "vid:pid dropped")
ok(vb.mic_name("Default - Microphone (AT2020USB+) (0909:001c)") == "Microphone (AT2020USB+)", "Default - prefix dropped")
ok(vb.mic_key("Microphone (AT2020USB+) (0909:001c)") == vb.mic_key("Communications - Microphone (AT2020USB+) (1234:abcd)")
   == "microphone-at2020usb", "renumbered / prefixed labels → same key")
ok(vb.mic_key("") == "default" and vb.mic_key("   ") == "default", "no label → 'default'")
ok(vb.mic_key("Microphone Array (Realtek(R) Audio)") != vb.mic_key("Microphone (AT2020USB+)"), "different mics → different keys")

print("buckets + scoring")
ok([vb.bucket(s) for s in (0.3, 0.79, 0.8, 1.49, 1.5, 4.0)] == ["short", "short", "mid", "mid", "long", "long"], "bucket edges 0.8 / 1.5 s")
E = vb._rows([clip() for _ in range(10)])
e = clip()
s = E @ e
ok(abs(vb.topk_score(E, e, 3) - float(np.sort(s)[-3:].mean())) < 1e-6, "top-3 = mean of the 3 closest")
ok(abs(vb.topk_score(E[:2], e, 3) - float(s[:2].mean())) < 1e-6, "k capped at bank size")
ok(vb.topk_score(vb._rows([]), e) == 0.0, "empty bank scores 0")
loo = vb.loo_scores(E, 3)
S = E @ E.T
np.fill_diagonal(S, -9)
ok(abs(loo[0] - np.sort(S[0])[-3:].mean()) < 1e-5 and loo.max() < 0.999, "leave-one-out never counts the clip itself")


def enroll_set(noisy_round=None):
    embs, secs, rounds = [], [], []
    for r in range(4):
        for _ in range(6):
            embs.append(clip(r=1.6 if r == noisy_round else 0.8)); secs.append(float(rng.uniform(2.0, 4.0))); rounds.append(r)
    for _ in range(6):
        embs.append(clip(r=1.05)); secs.append(float(rng.uniform(0.45, 0.75))); rounds.append(4)
    return embs, secs, rounds


print("bars from enrollment")
embs, secs, rounds = enroll_set()
rep = vb.compute_bars(embs, secs, rounds, 3, speaker.ROUND_NAMES)
b = rep["bars"]
ok(set(b) == {"short", "mid", "long"}, f"three bars {b}")
ok(b["short"] <= b["mid"] <= b["long"], "short ≤ mid ≤ long")
ok(all(vb.FLOORS[k] <= v <= vb.CEIL for k, v in b.items()), "every bar inside its floor / ceiling")
ok(rep["count"]["short"] == 6 and rep["count"]["long"] == 24 and "mid" not in rep["low"], f"counts {rep['count']}, mid derived")
ok(rep["quality"] in ("good", "ok"), f"consistent lines → {rep['quality']} (p10 {rep['p10']})")
ok(len(rep["rounds"]) == 5 and rep["rounds"][4]["name"] == "Short words" and not any(x["weak"] for x in rep["rounds"]),
   "5 round reports, none weak")
bank = vb.Bank("microphone-at2020usb", "Microphone (AT2020USB+)", embs, [{"secs": s, "round": r} for s, r in zip(secs, rounds)])
bank.recompute(3, speaker.ROUND_NAMES)


class C:   # config stand-in
    SPEAKER_THRESHOLD, SPEAKER_SHORT_S, SPEAKER_SHORT_RELIEF, SPEAKER_ECHO_MARGIN, SPEAKER_BAR_NUDGE = 0.40, 1.0, 0.08, 0.15, 0.0


me_long = [bank.score(clip(r=0.8), 3) >= bank.bar(3.0, speaking=False, cfg=C) for _ in range(300)]
me_short = [bank.score(clip(r=1.05), 3) >= bank.bar(0.6, speaking=False, cfg=C) for _ in range(300)]
strangers = [bank.score(stranger(), 3) >= bank.bar(0.6, speaking=False, cfg=C) for _ in range(1000)]
ok(np.mean(me_long) >= 0.97, f"his new long lines pass {np.mean(me_long):.1%}")
ok(np.mean(me_short) >= 0.90, f"his new short words pass {np.mean(me_short):.1%}")
ok(np.mean(strangers) <= 0.01, f"strangers fail even on the short bar ({np.mean(strangers):.1%} through)")
ok(bank.bar(3.0, speaking=True, cfg=C) == round(b["long"] + 0.15, 3), "ORA talking adds the echo margin")
C.SPEAKER_BAR_NUDGE = 0.05
ok(bank.bar(0.5, speaking=False, cfg=C) == round(b["short"] + 0.05, 3), "nudge moves the v2 bars")
C.SPEAKER_BAR_NUDGE = 0.0

embs_n, secs_n, rounds_n = enroll_set(noisy_round=2)
rep_n = vb.compute_bars(embs_n, secs_n, rounds_n, 3, speaker.ROUND_NAMES)
ok([x["name"] for x in rep_n["rounds"] if x["weak"]] == ["Loud"], f"a noisy round is flagged weak: {[(x['name'], x['median']) for x in rep_n['rounds']]}")
rep_p = vb.compute_bars([stranger() for _ in range(30)], [3.0] * 30, [0] * 30)
ok(rep_p["quality"] == "poor" and all(v >= vb.FLOORS[k] for k, v in rep_p["bars"].items()),
   f"inconsistent clips → poor, bars stay on the floors {rep_p['bars']}")
rep_thin = vb.compute_bars([clip() for _ in range(5)], [3.0] * 5)
ok(rep_thin["bars"]["short"] <= rep_thin["bars"]["mid"] <= rep_thin["bars"]["long"], "long-only bank: short ≤ mid ≤ long")
ok(set(rep_thin["bars"]) == {"short", "mid", "long"}, "thin buckets borrowed")

print("legacy print")
leg = vb.Bank.from_legacy(ME, {"n": 5, "quality": "good", "created": "2026-09-22 21:04:11"})
ok(leg.legacy and leg.n == 1 and leg.info["n_lines"] == 5, "old voiceprint → 1-clip legacy bank")
x = clip()
ok(abs(leg.score(x, 3) - float(ME @ x)) < 1e-6, "legacy score = the old single-vector cosine")
ok(leg.bar(2.0, speaking=False, cfg=C) == 0.40 and leg.bar(0.6, speaking=False, cfg=C) == 0.32
   and leg.bar(2.0, speaking=True, cfg=C) == 0.55, "legacy bar = the A3 rule (0.40 / 0.32 short / +0.15 talking)")

print("files")
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d) / "voiceprints" / "microphone-at2020usb.npz"
    bank.lmeta = [{"score": 0.7, "secs": 2.2, "t": "2026-10-10 20:00:00"}]
    bank.learned = vb._rows([clip()])
    bank.save(p)
    b2 = vb.Bank.load(p)
    ok(b2.key == bank.key and b2.label == bank.label and b2.n == 30 and len(b2.learned) == 1, "bank round-trips (enrolled + learned)")
    ok(np.allclose(b2.enrolled, bank.enrolled) and b2.bars == bank.bars and b2.emeta == bank.emeta, "embeddings, bars, clip records kept")
    ok(abs(b2.score(x, 3) - bank.score(x, 3)) < 1e-6, "same score after reload")
    ok(not list(p.parent.glob("*.tmp.npz")), "no temp file left")
    before = b2.enrolled.copy()
    b2.replace_round(2, [clip() for _ in range(6)], [3.1] * 6)
    keep = [i for i, m in enumerate(bank.emeta) if m["round"] != 2]
    ok(b2.n == 30 and sum(m["round"] == 2 for m in b2.emeta) == 6 and [m["round"] for m in b2.emeta] == sorted(m["round"] for m in b2.emeta),
       "redo round: same count, still ordered by round")
    ok(all(any(np.allclose(before[i], row) for row in b2.enrolled) for i in keep), "redo round leaves the other rounds' clips alone")
    ok(not any(np.allclose(before[i], row) for i, m in enumerate(bank.emeta) if m["round"] == 2 for row in b2.enrolled),
       "redo round drops that round's old clips")

print("speaker: per-mic prints")
tmp = tempfile.TemporaryDirectory()
root = pathlib.Path(tmp.name)
config.MEMORY_DIR = str(root / "memory")
old_root = config.ROOT
config.ROOT = root
config.SPEAKER_TOPK = 3
config.AUDIO_INPUT_LABEL = ""
os.makedirs(config.MEMORY_DIR)
np.savez(speaker.Speaker.path(), emb=ME.astype(np.float32), meta=np.array(json.dumps({"n": 5, "quality": "good", "created": "2026-09-22 21:04:11"})))
sp = speaker.Speaker()
ok(sp.load_profile() and sp.legacy is not None and not sp.banks, "old voiceprint.npz alone → legacy print loaded")
ok(sp.status()["legacy"] and sp.status()["enrolled"], "status: enrolled, legacy")
at = vb.Bank("microphone-at2020usb", "Microphone (AT2020USB+)", embs, [{"secs": s, "round": r} for s, r in zip(secs, rounds)])
at.recompute(3, speaker.ROUND_NAMES)
sp.save_bank(at)
rt_embs = [clip(OTHER_ME) for _ in range(30)]
rt = vb.Bank("microphone-array-realtek-r-audio", "Microphone Array (Realtek(R) Audio)", rt_embs, [{"secs": 3.0, "round": i // 6} for i in range(30)])
rt.recompute(3, speaker.ROUND_NAMES)
sp.save_bank(rt)
(sp.bank_dir() / "broken.npz").write_bytes(b"junk")
sp2 = speaker.Speaker()
ok(sp2.load_profile() and set(sp2.banks) == {at.key, rt.key} and sp2.legacy is not None, "two mic banks + legacy load; a corrupt bank is skipped")
ok(sp2.set_mic("Microphone (AT2020USB+) (0909:001c)") and sp2.bank_for()[0].key == at.key and sp2.bank_for()[1], "AT2020 opened → its own print")
ok(not sp2.set_mic("Default - Microphone (AT2020USB+) (0909:001c)"), "same mic, other label → no change")
ok(sp2.set_mic("Microphone Array (Realtek(R) Audio) (8086:9d71)") and sp2.bank_for()[0].key == rt.key, "Realtek opened → Realtek print")
sp2.set_mic("Headset (BZINK-BA36)")
st = sp2.status()
ok(not st["mic_has_print"] and st["mic"] == "Headset (BZINK-BA36)" and not st["own"], "new mic: status says no print of its own")
ok(len(st["prints"]) == 3 and len(st["rounds"]) == 5 and len(st["lines"]) == 30, "status lists 3 prints, 5 rounds, 30 lines")
fb, own = sp2.bank_for(clip(OTHER_ME, 0.5))
ok(fb.key == rt.key and not own, "no print for this mic → the print that scores the clip best")
ok(sp2.bank_for()[0].key in (at.key, rt.key), "without a clip → newest new-style print, not the legacy one")


class FakeSpk(speaker.Speaker):
    def __init__(self, src):
        super().__init__(); self.model = object(); self.banks = dict(src.banks); self.legacy = src.legacy
        self.mic_label = src.mic_label; self.next = None
    async def embed(self, audio):
        return self.next if self.next is not None else clip()


fs = FakeSpk(sp2)
fs.set_mic("Microphone (AT2020USB+) (0909:001c)")
config.SPEAKER_ECHO_MARGIN = 0.15
audio = np.zeros(int(config.SAMPLE_RATE * 2.5), dtype=np.float32)
r = asyncio.run(fs.check(audio, ora_speaking=False, want_emb=True))
ok(r["ok"] and r["print"] == at.key and r["own"] and r["bucket"] == "long" and r["bar"] == at.bars["long"] and "emb" in r,
   f"check on the AT2020: own print, long bar {r}")
fs.next = stranger()
r = asyncio.run(fs.check(np.zeros(int(config.SAMPLE_RATE * 0.6), dtype=np.float32), ora_speaking=False))
ok(not r["ok"] and r["bucket"] == "short" and r["bar"] == at.bars["short"], f"stranger 'yes' fails the short bar {r}")
fs.set_mic("Headset (BZINK-BA36)"); fs.next = clip(OTHER_ME, 0.6)
r = asyncio.run(fs.check(audio, ora_speaking=True))
ok(r["print"] == rt.key and not r["own"] and r["bar"] == round(rt.bars["long"] + 0.15, 3), f"fallback print + echo margin {r}")
empty = FakeSpk(speaker.Speaker()); empty.banks, empty.legacy = {}, None
try:
    asyncio.run(empty.check(audio, ora_speaking=False)); ok(False, "no print → check raises (gate lets the line through)")
except RuntimeError:
    ok(True, "no print → check raises (gate lets the line through)")

print("speaker: delete + archive")
sp2.set_mic("Headset (BZINK-BA36)")
ok(sp2.delete_profile() == "old print" and sp2.legacy is None and not speaker.Speaker.path().exists() and len(sp2.banks) == 2,
   "mic without its own print: delete removes the old print, never another mic's")
np.savez(speaker.Speaker.path(), emb=ME.astype(np.float32), meta=np.array(json.dumps({"n": 5})))
sp2.load_profile()
dest = sp2.archive_legacy()
ok(dest and pathlib.Path(dest).exists() and "_to_delete" in dest and not speaker.Speaker.path().exists() and sp2.legacy is None,
   "archive_legacy moves voiceprint.npz into _to_delete/")
sp2.set_mic("Microphone (AT2020USB+)")
ok(sp2.delete_profile() == "Microphone (AT2020USB+)" and at.key not in sp2.banks
   and not (sp2.bank_dir() / f"{at.key}.npz").exists(), "delete on the AT2020 removes only its print")

print("enrollment v2 (session)")
from ora import session as sess_mod  # noqa: E402

np.savez(speaker.Speaker.path(), emb=ME.astype(np.float32), meta=np.array(json.dumps({"n": 5})))
base = speaker.Speaker(); base.load_profile()
fs = FakeSpk(base); fs.set_mic("Microphone (AT2020USB+) (0909:001c)")
S = sess_mod.Session.__new__(sess_mod.Session)
sent, notes = [], []
async def send_json(m): sent.append(m)
async def notice(t, level="info"): notes.append(t)
async def status(): sent.append({"type": "speaker_status", **fs.status()})
S.send_json, S.notice, S.send_speaker_status = send_json, notice, status
S._spk = lambda: fs
S.turn = None; S.enroll = None


def say(secs, emb=None):
    fs.next = emb
    asyncio.run(S._enroll_clip(np.zeros(int(config.SAMPLE_RATE * secs), dtype=np.float32)))


asyncio.run(S.enroll_start())
m = sent[-1]
ok(m["state"] == "line" and m["total"] == 30 and m["round_name"] == "Normal" and m["in_round"] == 1 and m["round_total"] == 6
   and m["line"] == speaker.ENROLL_ROUNDS[0]["lines"][0], "starts at line 1 of 30, round Normal")
say(0.9)
ok(sent[-1]["state"] == "retry" and "read the whole line" in sent[-1]["reason"] and S.enroll["i"] == 0, "0.9 s read line → retry")
for i in range(24):
    say(2.6, clip())
m = sent[-1]
ok(m["state"] == "line" and m["round_name"] == "Short words" and m["short"] and m["line"] == "Yes", "after 24 lines → short words")
say(0.1)
ok(sent[-1]["state"] == "retry" and "louder" in sent[-1]["reason"], "a blip → say it louder")
say(3.4)
ok(sent[-1]["state"] == "retry" and "one word" in sent[-1]["reason"], "3.4 s for one word → retry")
for i in range(6):
    say(0.6, clip(r=1.05))
done = [x for x in sent if x.get("state") == "done"][-1]
ok(S.enroll is None and done["n"] == 30 and done["mic"] == "Microphone (AT2020USB+)" and set(done["bars"]) == {"short", "mid", "long"},
   f"done: 30 clips, bars {done['bars']}, quality {done['quality']}")
ok(len(done["rounds"]) == 5 and done["archived"], "done lists 5 rounds; old print archived")
f = fs.bank_dir() / "microphone-at2020usb.npz"
ok(f.exists() and vb.Bank.load(f).n == 30 and fs.legacy is None and not speaker.Speaker.path().exists(), "bank saved for the AT2020, legacy gone")
ok(any(x.get("type") == "speaker_status" and x["mic_has_print"] for x in sent), "status pushed: this mic has a print")
ok(notes and "Voiceprint saved for Microphone (AT2020USB+)" in notes[-1], f"notice: {notes[-1] if notes else None}")
ok(not any("emb" in x for x in sent if x.get("type") == "enroll"), "no embeddings sent to the UI")

before = vb.Bank.load(f)
sent.clear()
asyncio.run(S.enroll_start(2))
ok(sent[-1]["state"] == "line" and sent[-1]["total"] == 6 and sent[-1]["round_name"] == "Loud" and sent[-1]["redo"] == 2, "redo Loud: 6 lines")
for i in range(6):
    say(2.8, clip())
after = vb.Bank.load(f)
same = [i for i, m in enumerate(before.emeta) if m["round"] != 2]
ok(after.n == 30 and all(any(np.allclose(before.enrolled[i], row) for row in after.enrolled) for i in same),
   "redo kept the other 24 clips")
ok([x for x in sent if x.get("state") == "done"][-1]["redo"] == 2, "done says it was a redo")

fs.set_mic("Headset (BZINK-BA36)"); sent.clear()
asyncio.run(S.enroll_start(1))
ok(sent[-1]["state"] == "error" and S.enroll is None, "redo on a mic with no print → error, nothing started")
asyncio.run(S.enroll_start())
say(2.5, clip())
asyncio.run(S.enroll_cancel())
ok(S.enroll is None and sent[-1]["state"] == "cancelled" and not (fs.bank_dir() / "headset-bzink-ba36.npz").exists(),
   "cancel mid-way saves nothing")

config.ROOT = old_root
tmp.cleanup()
print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
sys.exit(1 if fails else 0)
