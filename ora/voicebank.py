"""Voice bank (amendment A13 S1): one voiceprint per microphone, scored top-k.

A print is no longer one averaged vector. Each mic gets a bank file
(memory/voiceprints/<mic>.npz) holding every enrollment clip's ECAPA embedding
(never changed by learning) plus a rolling `learned` set (S2). A line scores the
mean of its K closest clips (enrolled ∪ learned), and the bar depends on the
line's length bucket — set from HIS enrollment scores so it sits under his own
low end and over the stranger range, instead of one global 0.32.

The old memory/voiceprint.npz (5 lines averaged) loads as a 1-clip `legacy` bank
scored exactly as before (config.SPEAKER_THRESHOLD bar) until he re-enrolls.

Pure numpy, no model, no I/O beyond the npz files — unit-tested in tests/test_voicebank.py.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------- tuning constants
SHORT_MAX_S = 0.8          # < 0.8 s  → "short"  ("yes", "stop")
MID_MAX_S = 1.5            # < 1.5 s  → "mid"; ≥ 1.5 s → "long"
BUCKETS = ("short", "mid", "long")
STRANGER_HI = 0.30         # top-3 ECAPA scores of other voices against a 30-clip bank mostly sit below this
FLOORS = {"short": 0.24, "mid": 0.28, "long": 0.30}   # a bar never drops under these (stranger guard)
CEIL = 0.60                # nor rises over this (a bar above his own typical score locks him out)
MIN_PER_BUCKET = 3         # fewer own clips than this in a bucket → bar derived from the neighbour
NEIGHBOUR_STEP = 0.04      # short sits this far under mid, mid under long, when derived
GOOD_P10, OK_P10 = 0.55, 0.42   # quality from the 10th-percentile leave-one-out score of the read lines
WEAK_ROUND_DROP = 0.12     # a round whose median sits this far under the overall median is "weak" → redo it
LEARNED_MAX = 200          # S2 rolling cap (format carries it from S1 on)
LEARN_MIN_S = 2.0          # S2: only lines this long teach the print (short clips are noisy)
LEARN_MARGIN = 0.06        # ... and only when they clear the sentence bar by this much against the ENROLLED clips
LEARN_DUP = 0.92           # a line this close to a clip already in the bank adds nothing → skipped


# ---------------------------------------------------------------- helpers
def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _rows(E) -> np.ndarray:
    E = np.asarray(E, dtype=np.float32)
    if E.size == 0:
        return np.zeros((0, 192), dtype=np.float32)
    E = E.reshape(-1, E.shape[-1])
    n = np.linalg.norm(E, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (E / n).astype(np.float32)


_VIDPID = re.compile(r"\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$", re.I)
_PREFIX = re.compile(r"^\s*(default|communications)\s*-\s*", re.I)


def mic_name(label: str) -> str:
    """'Default - Microphone (AT2020USB+) (0909:001c)' → 'Microphone (AT2020USB+)'.
    Windows renumbering (vid:pid) and the browser's Default/Communications prefix are dropped."""
    s = _PREFIX.sub("", _VIDPID.sub("", (label or "").strip())).strip()
    return s


def mic_key(label: str) -> str:
    """File-safe key for a mic label; '' (Windows default, label unknown) → 'default'."""
    s = re.sub(r"[^a-z0-9]+", "-", mic_name(label).lower()).strip("-")[:60]
    return s or "default"


def bucket(secs: float) -> str:
    return "short" if secs < SHORT_MAX_S else "mid" if secs < MID_MAX_S else "long"


def topk_score(E: np.ndarray, e: np.ndarray, k: int = 3) -> float:
    """Mean cosine of the k closest bank clips to `e` (all rows unit length)."""
    if E is None or len(E) == 0:
        return 0.0
    s = E @ normalize(e)
    k = max(1, min(int(k), len(s)))
    return float(np.mean(np.partition(s, -k)[-k:]))


def loo_scores(E: np.ndarray, k: int = 3) -> np.ndarray:
    """Each clip scored against the rest of the bank — what a brand-new line will score,
    not the inflated self-match."""
    E = _rows(E)
    n = len(E)
    if n < 2:
        return np.ones(n, dtype=np.float32)
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    k = max(1, min(int(k), n - 1))
    top = -np.sort(-S, axis=1)[:, :k]
    return top.mean(axis=1).astype(np.float32)


def _low_end(x: np.ndarray) -> float:
    return float(np.percentile(x, 10)) if len(x) >= 10 else float(np.min(x))


def compute_bars(E: np.ndarray, secs: list, rounds: Optional[list] = None, k: int = 3,
                 round_names: Optional[list] = None) -> dict:
    """Bars per length bucket + quality, from leave-one-out scores of his own clips.

    bar = midpoint between his low end in that bucket and the stranger range,
    clamped to [FLOORS[b], CEIL]; buckets with < MIN_PER_BUCKET clips borrow from
    the neighbour; short ≤ mid ≤ long always."""
    E = _rows(E)
    secs = [float(s) for s in secs]
    rounds = list(rounds) if rounds is not None else [0] * len(E)
    loo = loo_scores(E, k)
    b_of = [bucket(s) for s in secs]
    low, count = {}, {}
    for b in BUCKETS:
        x = np.array([loo[i] for i in range(len(E)) if b_of[i] == b], dtype=np.float32)
        count[b] = int(len(x))
        if len(x) >= MIN_PER_BUCKET:
            low[b] = round(_low_end(x), 3)
    bars = {}
    for b in BUCKETS:
        if b in low:
            bars[b] = round(min(CEIL, max(FLOORS[b], (low[b] + STRANGER_HI) / 2)), 3)
    # borrow for thin buckets: long ← mid ← short (upward), then short ← mid ← long (downward)
    if "long" not in bars and "mid" in bars:
        bars["long"] = round(min(CEIL, bars["mid"] + NEIGHBOUR_STEP), 3)
    if "mid" not in bars and "long" in bars:
        bars["mid"] = round(max(FLOORS["mid"], bars["long"] - NEIGHBOUR_STEP), 3)
    if "mid" not in bars and "short" in bars:
        bars["mid"] = round(min(CEIL, bars["short"] + NEIGHBOUR_STEP), 3)
    if "long" not in bars and "mid" in bars:
        bars["long"] = round(min(CEIL, bars["mid"] + NEIGHBOUR_STEP), 3)
    if "short" not in bars and "mid" in bars:
        bars["short"] = round(max(FLOORS["short"], bars["mid"] - NEIGHBOUR_STEP), 3)
    if bars:                               # monotonic: a shorter line never needs a higher score
        bars["mid"] = min(bars["mid"], bars["long"])
        bars["short"] = min(bars["short"], bars["mid"])
        bars = {b: bars[b] for b in BUCKETS}
    # quality over the read lines (round < 4); fall back to everything
    read = np.array([loo[i] for i in range(len(E)) if rounds[i] < 4 and secs[i] >= SHORT_MAX_S], dtype=np.float32)
    if len(read) < 3:
        read = loo
    p10 = _low_end(read) if len(read) else 0.0
    quality = "good" if p10 >= GOOD_P10 else "ok" if p10 >= OK_P10 else "poor"
    med = float(np.median(loo)) if len(loo) else 0.0
    rep = []
    for r in sorted(set(rounds)):
        x = np.array([loo[i] for i in range(len(E)) if rounds[i] == r], dtype=np.float32)
        if not len(x):
            continue
        rmed = float(np.median(x))
        rep.append({"round": int(r), "name": (round_names[r] if round_names and 0 <= r < len(round_names) else str(r)),
                    "n": int(len(x)), "median": round(rmed, 3), "low": round(float(np.min(x)), 3),
                    "weak": bool(rmed < med - WEAK_ROUND_DROP)})
    return {"bars": bars, "low": low, "count": count, "quality": quality, "p10": round(p10, 3),
            "median": round(med, 3), "rounds": rep, "worst": round(float(np.min(loo)), 3) if len(loo) else 0.0}


# ---------------------------------------------------------------- bank
class Bank:
    def __init__(self, key: str, label: str = "", enrolled=None, emeta: Optional[list] = None,
                 learned=None, lmeta: Optional[list] = None, legacy: bool = False, info: Optional[dict] = None):
        self.key = key
        self.label = label
        self.enrolled = _rows(enrolled if enrolled is not None else [])
        self.emeta = list(emeta or [{"secs": 2.0, "round": 0} for _ in range(len(self.enrolled))])
        self.learned = _rows(learned if learned is not None else [])
        self.lmeta = list(lmeta or [])
        self.legacy = legacy
        self.info = dict(info or {})          # created, model, bars, quality, rounds, …
        self._all: Optional[np.ndarray] = None

    # ---- shape
    @property
    def n(self) -> int:
        return len(self.enrolled)

    def all(self) -> np.ndarray:
        if self._all is None:
            self._all = self.enrolled if not len(self.learned) else np.vstack([self.enrolled, self.learned])
        return self._all

    @property
    def bars(self) -> dict:
        return dict(self.info.get("bars") or {})

    # ---- scoring
    def score(self, e: np.ndarray, k: int = 3) -> float:
        return topk_score(self.all(), e, k)

    def bar(self, secs: float, *, speaking: bool, cfg) -> float:
        """Accept bar for a line of `secs`. Legacy print: the A3 rule (one global bar,
        short relief). v2: per-bucket bar from enrollment + SPEAKER_BAR_NUDGE."""
        if self.legacy or not self.bars:
            t = float(cfg.SPEAKER_THRESHOLD)
            if secs < float(cfg.SPEAKER_SHORT_S):
                t -= float(cfg.SPEAKER_SHORT_RELIEF)
        else:
            t = float(self.bars.get(bucket(secs), self.bars.get("long", cfg.SPEAKER_THRESHOLD)))
            t += float(getattr(cfg, "SPEAKER_BAR_NUDGE", 0.0))
        if speaking:
            t += float(cfg.SPEAKER_ECHO_MARGIN)
        return round(min(0.95, max(0.05, t)), 3)

    def recompute(self, k: int = 3, round_names: Optional[list] = None) -> dict:
        rep = compute_bars(self.enrolled, [m.get("secs", 2.0) for m in self.emeta],
                           [m.get("round", 0) for m in self.emeta], k, round_names)
        self.info.update({"bars": rep["bars"], "quality": rep["quality"], "p10": rep["p10"],
                          "rounds": rep["rounds"], "low": rep["low"], "count": rep["count"], "worst": rep["worst"]})
        self._all = None
        return rep

    def replace_round(self, r: int, embs: list, secs: list) -> None:
        keep = [i for i, m in enumerate(self.emeta) if m.get("round") != r]
        E = [self.enrolled[i] for i in keep] + [normalize(e) for e in embs]
        M = [self.emeta[i] for i in keep] + [{"secs": round(float(s), 2), "round": int(r)} for s in secs]
        order = sorted(range(len(M)), key=lambda i: M[i]["round"])
        self.enrolled = _rows([E[i] for i in order]) if E else _rows([])
        self.emeta = [M[i] for i in order]
        self._all = None

    # ---- self-learning (A13 S2)
    def enrolled_score(self, e: np.ndarray, k: int = 3) -> float:
        """Top-k against the enrollment clips only — learning is judged here, never
        against learned clips, so the print can't drift toward a voice it learned."""
        return topk_score(self.enrolled, e, k)

    def learn_bar(self) -> float:
        b = self.bars
        base = b.get("long") if b else None
        return round(min(0.95, float(base if base is not None else 0.40) + LEARN_MARGIN), 3)

    def nearest(self, e: np.ndarray) -> float:
        A = self.all()
        return float(np.max(A @ normalize(e))) if len(A) else -1.0

    def learn(self, e: np.ndarray, secs: float, *, score: float = 0.0, src: str = "auto",
              k: int = 3, force: bool = False, cap: int = LEARNED_MAX) -> tuple:
        """Add one line to `learned`. Returns (added, why). `force` (Grant pressed
        "That was me") skips the length + enrolled-score tests, never the duplicate test.
        Oldest learned clip drops out past `cap`."""
        if self.legacy or not self.n:
            return False, "old print — re-learn your voice first"
        e = normalize(e)
        es = self.enrolled_score(e, k)
        if not force:
            if secs < LEARN_MIN_S:
                return False, f"too short ({secs:.1f} s)"
            if es < self.learn_bar():
                return False, f"not sure enough ({es:.2f} < {self.learn_bar():.2f})"
        near = self.nearest(e)
        if near >= LEARN_DUP:
            return False, f"already known ({near:.2f})"
        self.learned = np.vstack([self.learned, e[None, :]]) if len(self.learned) else e[None, :].astype(np.float32)
        self.lmeta.append({"secs": round(float(secs), 2), "score": round(float(score), 3), "enrolled": round(es, 3),
                           "t": time.strftime("%Y-%m-%d %H:%M:%S"), "src": src})
        cap = max(0, int(cap))
        if len(self.learned) > cap:
            drop = len(self.learned) - cap
            self.learned, self.lmeta = self.learned[drop:], self.lmeta[drop:]
        self._all = None
        return True, f"learned ({es:.2f} vs enrolled, {len(self.learned)} learned)"

    def reset_learned(self) -> int:
        n = len(self.learned)
        self.learned, self.lmeta, self._all = _rows([]), [], None
        return n

    def summary(self) -> dict:
        return {"key": self.key, "mic": self.label or ("earlier mic" if self.legacy else self.key),
                "legacy": self.legacy, "n": self.n, "learned": len(self.learned),
                "quality": self.info.get("quality"), "created": self.info.get("created"),
                "bars": self.bars, "rounds": self.info.get("rounds") or []}

    # ---- files
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.info, "key": self.key, "label": self.label, "emeta": self.emeta, "lmeta": self.lmeta,
                "version": 2}
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, enrolled=self.enrolled.astype(np.float32), learned=self.learned.astype(np.float32),
                 meta=np.array(json.dumps(meta)))
        for i in range(5):                     # Windows: a reader may hold the old file for a moment
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if i == 4:
                    raise
                time.sleep(0.05 * (i + 1))

    @classmethod
    def load(cls, path: Path) -> "Bank":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        info = {k: v for k, v in meta.items() if k not in ("key", "label", "emeta", "lmeta", "version")}
        b = cls(meta.get("key") or Path(path).stem, meta.get("label", ""), z["enrolled"], meta.get("emeta"),
                z["learned"] if "learned" in z.files else None, meta.get("lmeta"), info=info)
        if len(b.enrolled) != len(b.emeta):
            raise ValueError(f"{len(b.enrolled)} clips but {len(b.emeta)} clip records")
        if len(b.learned) != len(b.lmeta):          # a learned set without its records is dropped, the print stays
            b.learned, b.lmeta = _rows([]), []
        return b

    @classmethod
    def from_legacy(cls, emb: np.ndarray, meta: Optional[dict] = None) -> "Bank":
        meta = dict(meta or {})
        return cls("legacy", "", [normalize(emb)], [{"secs": 2.0, "round": -1}], legacy=True,
                   info={"created": meta.get("created"), "quality": meta.get("quality"),
                         "n_lines": meta.get("n"), "model": meta.get("model")})


def pick_fallback(banks: dict, e: Optional[np.ndarray] = None, k: int = 3) -> Optional[Bank]:
    """No print for this mic: with a clip in hand, the bank that scores it highest;
    otherwise the newest v2 bank, then the legacy one."""
    if not banks:
        return None
    if e is not None:
        return max(banks.values(), key=lambda b: b.score(e, k))
    v2 = [b for b in banks.values() if not b.legacy]
    if v2:
        return max(v2, key=lambda b: str(b.info.get("created") or ""))
    return next(iter(banks.values()))


# ---------------------------------------------------------------- accept-rate stats (S2 panel + tools/speaker_report.py)
def stats(rows: list, key: str = "", days: float = 7.0, now: Optional[float] = None) -> dict:
    """Accept rate over speaker.jsonl rows from the last `days` (rows scored against
    print `key` when given). Barge-in snapshots are partial clips → left out.
    `ignored` = lines the gate dropped; `would_ignore` = shadow lines (Only me off)
    that scored under their bar."""
    now = time.time() if now is None else now
    lo = now - days * 86400
    out = {"days": days, "lines": 0, "accepted": 0, "ignored": 0, "would_ignore": 0, "shadow": 0,
           "by_bucket": {b: {"n": 0, "ok": 0} for b in BUCKETS}, "since": None}
    for r in rows:
        if r.get("barge") or "score" not in r:
            continue
        if key and r.get("print") not in (key,):
            continue
        ts = _row_time(r)
        if ts is None or ts < lo:
            continue
        out["lines"] += 1
        out["since"] = ts if out["since"] is None else min(out["since"], ts)
        ok = bool(r.get("ok"))
        if r.get("shadow"):
            out["shadow"] += 1
            if not ok:
                out["would_ignore"] += 1
        elif ok:
            out["accepted"] += 1
        else:
            out["ignored"] += 1
        b = r.get("bucket") or bucket(float(r.get("secs") or 0))
        if b in out["by_bucket"]:
            out["by_bucket"][b]["n"] += 1
            out["by_bucket"][b]["ok"] += int(ok)
    n_ok = sum(v["ok"] for v in out["by_bucket"].values())
    out["rate"] = round(n_ok / out["lines"], 3) if out["lines"] else None
    for v in out["by_bucket"].values():
        v["rate"] = round(v["ok"] / v["n"], 3) if v["n"] else None
    out["short_rate"] = out["by_bucket"]["short"]["rate"]
    if out["since"] is not None:
        out["since"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(out["since"]))
    return out


def _row_time(r: dict) -> Optional[float]:
    t = r.get("t") or r.get("ts")
    if isinstance(t, (int, float)):
        return float(t)
    if isinstance(t, str):
        try:
            return time.mktime(time.strptime(t[:19], "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            return None
    return None
