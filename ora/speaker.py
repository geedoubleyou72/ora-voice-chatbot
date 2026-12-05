"""Speaker verification (A3, voiceprint v2 = A13): ORA answers only the enrolled voice.

SpeechBrain ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb, Apache 2.0, EER 0.80 %
on VoxCeleb1) turns a clip into a 192-d embedding. A13: each microphone has its
own voice bank (ora/voicebank.py — every enrollment clip kept); a line scores the
mean of its SPEAKER_TOPK closest clips against a bar for its length, set from
Grant's own enrollment. The old single-vector memory/voiceprint.npz loads as the
legacy print (A3 rule: SPEAKER_THRESHOLD, short relief) until he re-enrolls.

Bars (live-tunable):
  per-length bars          from enrollment; SPEAKER_BAR_NUDGE moves them all
  SPEAKER_ECHO_MARGIN      added while ORA is talking — her voice is cloned from
                           Grant's, so her own echo must not pass as him

Runs on its own single thread so a barge-in check never waits behind Whisper.
The model loads lazily: at boot only if a voiceprint exists, otherwise when
enrollment starts. First load downloads ~80 MB into logs/cache/spkrec-ecapa;
later loads read that folder directly (no network).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
from typing import Optional

import numpy as np

from . import config, voicebank

log = logging.getLogger("ora.speaker")

MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"

# A13 enrollment v2 (~2 min): 24 read lines in 4 rounds + 6 short words. Rounds
# vary loudness and distance so the bank covers how he really talks to ORA;
# the short words set the bar for "yes" / "stop" lines.
ENROLL_ROUNDS = [
    {"id": "normal", "name": "Normal", "say": "Your normal voice — the way you talk to ORA.", "lines": [
        "Hey ORA, it's me. This is what my voice sounds like on a normal day.",
        "Remind me to check the printer queue before I head in tonight.",
        "What's the weather looking like for the rest of the week?",
        "Pull up my notes on the roadster and read me the last entry.",
        "Can you summarize my email from this morning, just the important ones?",
        "Set a timer for twenty minutes while the resin cures.",
    ]},
    {"id": "quiet", "name": "Quiet", "say": "Quietly — like it's late and someone's asleep in the next room.", "lines": [
        "Keep it down, I just want a quick answer this time.",
        "How long until the next race starts on Sunday?",
        "Turn the volume down a little and read me the next one.",
        "What did we talk about yesterday afternoon?",
        "Add sanding paper and a new nozzle to my shopping list.",
        "Thanks, that's all I needed for tonight.",
    ]},
    {"id": "loud", "name": "Loud", "say": "Louder — like you're across the shop with a machine running.", "lines": [
        "ORA, can you hear me over the compressor right now?",
        "Start the playlist I was listening to on Friday.",
        "What's the torque spec for the lug nuts on the roadster?",
        "Read that last part again, I missed the middle.",
        "Make a note: the left vise jaw needs a new pad.",
        "How much filament is left on the spool in the Kobra?",
    ]},
    {"id": "back", "name": "Leaning back", "say": "Lean back or step a little away from the mic — normal voice.", "lines": [
        "I'm leaning back in the chair, can you still understand me?",
        "Give me three ideas for a weekend project in the shop.",
        "Who won the race last weekend, and by how much?",
        "Tell me something interesting about how lightning forms.",
        "Look at my calendar and tell me what's coming up next.",
        "That sounds good. Let's pick this up again tomorrow morning.",
    ]},
    {"id": "short", "name": "Short words", "say": "One word at a time — say it, then pause.", "short": True, "lines": [
        "Yes", "Stop", "Okay", "No", "Thanks", "ORA",
    ]},
]
ENROLL_LINES = [ln for r in ENROLL_ROUNDS for ln in r["lines"]]
ROUND_NAMES = [r["name"] for r in ENROLL_ROUNDS]
ENROLL_MIN_S = 1.5         # a read line shorter than this is a false start, not a line
ENROLL_WORD_MIN_S = 0.25   # a short word needs at least this much audio
ENROLL_WORD_MAX_S = 3.0    # … and more than this is not one word


# ---------------------------------------------------------------- pure helpers (tested)
def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def emb_b64(e: np.ndarray) -> str:
    """A13 S0: compact embedding for speaker.jsonl (float16, ~512 base64 chars) so
    bars and scoring can be tuned later by replaying real lines."""
    import base64
    return base64.b64encode(np.asarray(e, dtype=np.float16).tobytes()).decode("ascii")


def emb_from_b64(s: str) -> np.ndarray:
    import base64
    return normalize(np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(normalize(a), normalize(b)))


# ---------------------------------------------------------------- engine
class Speaker:
    def __init__(self):
        self.model = None
        self.device = "cpu"
        self.load_error = ""
        self.banks: dict[str, voicebank.Bank] = {}     # v2 prints, one per mic (memory/voiceprints/<mic>.npz)
        self.legacy: Optional[voicebank.Bank] = None   # the old 5-line voiceprint.npz until he re-enrolls
        self.mic_label = ""                            # the mic the browser actually opened (A13 per-mic prints)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ora-spk")
        self._load_lock = asyncio.Lock()
        import threading
        self._save_lock = threading.Lock()             # learn saves (S2) never race each other on the .tmp.npz

    # ---- files
    @staticmethod
    def _mem():
        from pathlib import Path
        return Path(config.MEMORY_DIR or str(config.ROOT / "memory"))

    @classmethod
    def path(cls):
        """The A3 single-vector voiceprint (read as the legacy print)."""
        return cls._mem() / "voiceprint.npz"

    @classmethod
    def bank_dir(cls):
        return cls._mem() / "voiceprints"

    @property
    def profile(self) -> Optional[dict]:
        """Compat view of the print in use (None = not enrolled anywhere)."""
        b = self.bank_for()[0]
        if b is None:
            return None
        return {"emb": b.enrolled[0] if b.n else None, "n": b.info.get("n_lines") or b.n,
                "quality": b.info.get("quality"), "created": b.info.get("created"), "key": b.key}

    @profile.setter
    def profile(self, prof: Optional[dict]) -> None:
        """Tests / callers holding one vector: None clears every print; a dict with
        "emb" becomes the legacy print."""
        if prof is None:
            self.banks, self.legacy = {}, None
        else:
            self.legacy = voicebank.Bank.from_legacy(prof["emb"], prof)

    def load_profile(self) -> bool:
        """Load every per-mic bank + the legacy print. True when any print exists."""
        self.banks, self.legacy = {}, None
        d = self.bank_dir()
        if d.is_dir():
            for f in sorted(d.glob("*.npz")):
                if f.name.endswith(".tmp.npz"):
                    continue
                try:
                    b = voicebank.Bank.load(f)
                    self.banks[b.key] = b
                except Exception as exc:
                    log.warning("voiceprint %s unreadable (%s) — ignoring it; re-learn on that mic", f.name, exc)
        p = self.path()
        if p.exists():
            try:
                z = np.load(p, allow_pickle=False)
                meta = json.loads(str(z["meta"]))
                self.legacy = voicebank.Bank.from_legacy(z["emb"], meta)
            except Exception as exc:
                log.warning("old voiceprint unreadable (%s) — ignoring it; re-enroll in Tune > Ears", exc)
        for b in self.banks.values():
            log.info("voiceprint loaded: %s — %d clips + %d learned, quality %s, bars %s, enrolled %s",
                     b.label or b.key, b.n, len(b.learned), b.info.get("quality", "?"), b.bars, b.info.get("created", "?"))
        if self.legacy:
            log.info("voiceprint loaded: old 5-line print (%s, enrolled %s)%s", self.legacy.info.get("quality", "?"),
                     self.legacy.info.get("created", "?"), " — fallback only" if self.banks else "")
        return bool(self.banks or self.legacy)

    def save_bank(self, b: voicebank.Bank) -> None:
        b.info["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        b.info["model"] = MODEL_ID
        b.save(self.bank_dir() / f"{b.key}.npz")
        self.banks[b.key] = b
        log.info("voiceprint saved for %s: %d clips, quality %s (p10 %.2f), bars %s",
                 b.label or b.key, b.n, b.info.get("quality"), b.info.get("p10", 0.0), b.bars)

    def archive_legacy(self) -> Optional[str]:
        """First v2 print saved → the old voiceprint.npz moves to _to_delete/ (kept, not deleted)."""
        p = self.path()
        self.legacy = None
        if not p.exists():
            return None
        dest = config.ROOT / "_to_delete" / f"voiceprint-v1-{time.strftime('%Y%m%d-%H%M%S')}.npz"
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, dest)
            log.info("old voiceprint archived → %s", dest)
            return str(dest)
        except OSError as exc:
            log.warning("old voiceprint not archived (%s) — it stays unused", exc)
            return None

    def delete_profile(self) -> str:
        """Delete the print for the mic in use (or the old print when that's what's in use).
        Returns what was deleted ('' = nothing)."""
        key = self.current_key()
        if key in self.banks:
            b = self.banks.pop(key)
            try:
                (self.bank_dir() / f"{key}.npz").unlink()
            except FileNotFoundError:
                pass
            log.info("voiceprint deleted for %s", b.label or key)
            return b.label or key
        if self.legacy is not None:
            self.legacy = None
            try:
                self.path().unlink()
            except FileNotFoundError:
                pass
            log.info("old voiceprint deleted")
            return "old print"
        return ""

    # ---- which print
    def set_mic(self, label: str) -> bool:
        """The browser opened a mic. True when that changes which print applies."""
        label = (label or "").strip()
        before = self.current_key()
        self.mic_label = label
        changed = self.current_key() != before
        if changed:
            own = self.current_key() in self.banks
            fb = self.bank_for()[0]
            log.info("voiceprint: mic → %s (%s)", voicebank.mic_name(label) or "Windows default",
                     "its own print" if own else f"no print yet — using {fb.label or fb.key}" if fb else "no print")
        return changed

    def current_label(self) -> str:
        return self.mic_label or config.AUDIO_INPUT_LABEL or ""

    def current_key(self) -> str:
        return voicebank.mic_key(self.current_label())

    def bank_for(self, e: Optional[np.ndarray] = None):
        """(bank, own): this mic's print, else the closest other one (best score for
        `e` when given), else the old print. (None, False) when nothing is enrolled."""
        own = self.banks.get(self.current_key())
        if own is not None:
            return own, True
        pool = dict(self.banks)
        if self.legacy is not None:
            pool["legacy"] = self.legacy
        return voicebank.pick_fallback(pool, e, config.SPEAKER_TOPK), False

    # ---- model
    def _load_sync(self) -> None:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        savedir = config.ROOT / "logs" / "cache" / "spkrec-ecapa"
        self.device = "cuda:0" if (config.SPEAKER_DEVICE in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
        kw = {"savedir": str(savedir), "run_opts": {"device": self.device}}
        try:   # Windows: symlinks need admin — copy the files instead (speechbrain >= 1.0)
            from speechbrain.utils.fetching import LocalStrategy
            kw["local_strategy"] = LocalStrategy.COPY
        except Exception:
            pass
        t0 = time.time()
        source = str(savedir) if (savedir / "hyperparams.yaml").exists() and (savedir / "embedding_model.ckpt").exists() else MODEL_ID
        self.model = EncoderClassifier.from_hparams(source=source, **kw)
        self.model.eval()
        # warm: one short pass so the first real check isn't the slow one
        with torch.inference_mode():
            self.model.encode_batch(torch.zeros(1, config.SAMPLE_RATE, device=self.device))
        log.info("speaker model ready on %s in %.1fs (%s)", self.device, time.time() - t0,
                 "local cache" if source != MODEL_ID else "downloaded")

    async def ensure_loaded(self) -> bool:
        if self.model is not None:
            return True
        async with self._load_lock:
            if self.model is not None:
                return True
            try:
                await asyncio.get_running_loop().run_in_executor(self._pool, self._load_sync)
                self.load_error = ""
                return True
            except Exception as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"[:300]
                log.error("speaker model failed to load: %s", self.load_error)
                return False

    def _embed_sync(self, audio: np.ndarray) -> np.ndarray:
        import torch
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            e = self.model.encode_batch(wav)
        return normalize(e.squeeze().detach().float().cpu().numpy())

    async def embed(self, audio: np.ndarray) -> np.ndarray:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self._embed_sync, audio)

    # ---- gate
    def enrolled(self) -> bool:
        return bool(self.banks or self.legacy is not None)

    def active(self) -> bool:
        return bool(config.SPEAKER_ONLY_ME and self.enrolled() and self.model is not None)

    def shadow_ready(self) -> bool:
        """A13 S0: a print + the model are there but Only me is off → score without gating."""
        return bool(config.SPEAKER_SHADOW and not config.SPEAKER_ONLY_ME
                    and self.enrolled() and self.model is not None)

    async def check(self, audio: np.ndarray, *, ora_speaking: bool, want_emb: bool = False) -> dict:
        """Score a clip: mean of its SPEAKER_TOPK closest clips in this mic's print (or
        the closest other print), against the bar for its length. Returns {ok, score,
        bar, bucket, print, own, ms, secs, mic} (+ "emb" base64 when want_emb — for
        speaker.jsonl only, never sent to the UI)."""
        t0 = time.perf_counter()
        secs = audio.size / config.SAMPLE_RATE
        e = await self.embed(audio)
        bank, own = self.bank_for(e)
        if bank is None:
            raise RuntimeError("no voiceprint")
        score = bank.score(e, config.SPEAKER_TOPK)
        bar = bank.bar(secs, speaking=ora_speaking, cfg=config)
        r = {"ok": score >= bar, "score": round(score, 3), "bar": bar, "bucket": voicebank.bucket(secs),
             "print": bank.key, "own": own,
             "ms": round((time.perf_counter() - t0) * 1000), "secs": round(secs, 2),
             "mic": self.current_label() or "default"}
        if want_emb:
            r["emb"] = emb_b64(e)
            r["_vec"] = e                       # S2 learning / ignored ring — popped before anything is logged or sent
        return r

    # ---- self-learning (A13 S2)
    def learn(self, e: np.ndarray, secs: float, *, score: float, src: str = "auto", force: bool = False) -> tuple:
        """Teach this mic's own print one line. (added, why, bank). Never a borrowed
        print — a line heard on mic A must not change mic B's print."""
        if not config.SPEAKER_LEARN and not force:
            return False, "self-learning is off", None
        b = self.banks.get(self.current_key())
        if b is None:
            return False, "this mic has no print of its own", None
        ok, why = b.learn(e, secs, score=score, src=src, k=config.SPEAKER_TOPK, force=force,
                          cap=int(config.SPEAKER_LEARN_MAX))
        return ok, why, b

    def save_learned(self, b: voicebank.Bank) -> None:
        """Persist a bank after learning (blocking; call off the event loop)."""
        with self._save_lock:
            b.save(self.bank_dir() / f"{b.key}.npz")

    def reset_learned(self) -> tuple:
        b = self.banks.get(self.current_key())
        if b is None:
            return 0, ""
        n = b.reset_learned()
        self.save_learned(b)
        log.info("voiceprint: learned clips reset for %s (%d removed)", b.label or b.key, n)
        return n, b.label or b.key

    def stats(self, days: float = 7.0) -> dict:
        """Accept-rate panel numbers from logs/metrics/speaker.jsonl (blocking read)."""
        from .log import METRICS_DIR
        b, own = self.bank_for()
        rows = []
        p = METRICS_DIR / "speaker.jsonl"
        if p.exists():
            with open(p, encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    try:
                        rows.append(json.loads(ln))
                    except ValueError:
                        continue
        key = b.key if b is not None and not b.legacy else ""
        out = voicebank.stats(rows, key, days)
        out.update({"mic": voicebank.mic_name(self.current_label()) or "Windows default", "print": key or None,
                    "own": own, "bars": b.bars if b is not None else {}, "learned": len(b.learned) if b is not None else 0,
                    "learn_max": int(config.SPEAKER_LEARN_MAX), "learning": bool(config.SPEAKER_LEARN),
                    "learn_bar": b.learn_bar() if b is not None and not b.legacy else None,
                    "last_learned": (b.lmeta[-1].get("t") if b is not None and b.lmeta else None)})
        return out

    def status(self) -> dict:
        b, own = self.bank_for()
        p = b.summary() if b else {}
        key = self.current_key()
        return {"enrolled": self.enrolled(), "only_me": bool(config.SPEAKER_ONLY_ME),
                "active": self.active(), "loaded": self.model is not None, "device": self.device,
                "error": self.load_error, "created": p.get("created"), "n": p.get("n"),
                "quality": p.get("quality"), "threshold": config.SPEAKER_THRESHOLD,
                "learned": p.get("learned") or 0, "learning": bool(config.SPEAKER_LEARN),
                "legacy": bool(b and b.legacy), "bars": p.get("bars") or {}, "rounds_report": p.get("rounds") or [],
                "mic": voicebank.mic_name(self.current_label()) or "Windows default", "mic_key": key,
                "mic_has_print": key in self.banks, "using": p.get("mic"), "own": own,
                "prints": [x.summary() for x in self.banks.values()] + ([self.legacy.summary()] if self.legacy else []),
                "lines": ENROLL_LINES,
                "rounds": [{"id": r["id"], "name": r["name"], "say": r["say"], "short": bool(r.get("short")),
                            "lines": r["lines"]} for r in ENROLL_ROUNDS]}
