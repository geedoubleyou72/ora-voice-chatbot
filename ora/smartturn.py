"""
A17 — Smart Turn v3 end-of-turn model (pipecat-ai/smart-turn-v3, BSD-2).

Scores "is he done talking?" from the audio itself (intonation, trailing
"um", unfinished phrase) instead of a fixed silence. Input is 16 kHz mono;
the last 8 s are kept, shorter clips are zero-padded at the FRONT (same as
pipecat's LocalSmartTurnAnalyzerV3), Whisper log-mel features (80 × 800),
ONNX on the CPU with one thread → p_complete (sigmoid).

N0 runs it in SHADOW: VadWorker hands each pause to `shadow()`, a single
background thread scores it and the row goes to logs/metrics/turnend.jsonl;
the silence rule still decides. N2 (`SMART_TURN = "on"`): while ORA is silent
the score decides — p ≥ threshold at 200 ms → turn ends; low → one re-score at
SMART_TURN_RESCORE_MS; SMART_TURN_MAX_WAIT_MS ends it regardless. While ORA
speaks (barge-in) and whenever the scorer is down, the silence rule decides. Nothing here can block the
VAD thread: the model loads and scores on its own thread, and any failure
(no model file, onnxruntime / transformers import) logs once and turns the
scorer off — ORA keeps working exactly as before.

Model file: models/smart-turn/*.onnx (tools/a17_check.bat downloads it).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import config

log = logging.getLogger("ora.smartturn")

SR = 16000
WINDOW_S = 8
MODEL_DIR = config.ROOT / "models" / "smart-turn"


def model_path() -> Optional[Path]:
    """The downloaded ONNX file — the CPU (int8) build when several are present."""
    if not MODEL_DIR.is_dir():
        return None
    files = sorted(MODEL_DIR.glob("*.onnx"))
    if not files:
        return None
    cpu = [f for f in files if "cpu" in f.name.lower()]
    return (cpu or files)[-1]          # sorted → newest version name last (v3.0 < v3.1 < v3.2)


def window(audio: np.ndarray) -> np.ndarray:
    """Last 8 s, zero-padded at the front to exactly 8 s (float32)."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = WINDOW_S * SR
    if a.size >= n:
        return a[-n:]
    return np.pad(a, (n - a.size, 0))


def _feature_extractor_cls():
    """Import WhisperFeatureExtractor from its own module, retrying.

    2026-11-13 14:33 run: `from transformers import WhisperFeatureExtractor` failed with
    ImportError in the server (fine in a17_check) — the embedder was importing
    transformers on another thread at the same moment and the lazy top-level module
    was half-built. The direct submodule path skips the lazy table; the retry covers
    a half-built package."""
    last = None
    for attempt in range(5):
        try:
            from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
            return WhisperFeatureExtractor
        except ModuleNotFoundError:
            raise                        # not installed — retrying won't help
        except ImportError as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise last


class SmartTurn:
    """One ONNX session. `score()` is thread-safe (onnxruntime run is)."""

    def __init__(self, path: Optional[Path] = None, threads: int = 1):
        self.path = path
        self.threads = max(1, int(threads))
        self.sess = None
        self.fe = None
        self.input_name = "input_features"

    def load(self) -> float:
        t0 = time.perf_counter()
        path = self.path or model_path()
        if path is None:
            raise FileNotFoundError(f"no Smart Turn model in {MODEL_DIR} — run tools\\a17_check.bat once")
        import onnxruntime as ort
        WhisperFeatureExtractor = _feature_extractor_cls()
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.fe = WhisperFeatureExtractor(chunk_length=WINDOW_S)
        self.path = path
        self.score(np.zeros(SR // 2, np.float32))          # first run allocates; keep it off a real turn
        return (time.perf_counter() - t0) * 1000.0

    def features(self, audio: np.ndarray) -> np.ndarray:
        f = self.fe(window(audio), sampling_rate=SR, return_tensors="np", do_normalize=True)
        return f.input_features.astype(np.float32)          # (1, 80, 800)

    def score(self, audio: np.ndarray) -> tuple[float, float]:
        """→ (p_complete 0..1, ms)."""
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.input_name: self.features(audio)})
        p = float(np.asarray(out[0]).reshape(-1)[0])
        return p, (time.perf_counter() - t0) * 1000.0


class ShadowScorer(threading.Thread):
    """Single background scorer shared by every VadWorker. Loads at start."""

    def __init__(self, model: Optional[SmartTurn] = None):
        super().__init__(name="ora-smartturn", daemon=True)
        self.model = model or SmartTurn(threads=config.SMART_TURN_THREADS)
        self.q: "queue.Queue[Optional[tuple]]" = queue.Queue(maxsize=32)
        self.ready = threading.Event()
        self.failed: Optional[str] = None

    def submit(self, audio: np.ndarray, done: Callable[[Optional[float], Optional[float], Optional[str]], None]) -> None:
        """done(p, ms, err) is called on this thread. Never blocks the caller."""
        if self.failed:
            done(None, None, self.failed)
            return
        try:
            self.q.put_nowait((np.array(audio[-WINDOW_S * SR:], dtype=np.float32), done))
        except queue.Full:
            done(None, None, "busy")

    def stop(self) -> None:
        self.q.put(None)

    def run(self) -> None:
        try:
            ms = self.model.load()
            log.info("smart turn: %s loaded in %.0f ms (CPU, %d thread) — %s",
                     self.model.path.name, ms, self.model.threads,
                     "ON: decides when you're done while ORA is quiet" if mode() == "on"
                     else "shadow: logs only, the silence rule decides")
            self.ready.set()
        except Exception as exc:
            self.failed = f"{type(exc).__name__}: {exc}"[:200]
            log.warning("smart turn off: %s", self.failed)
            self.ready.set()
        while True:
            item = self.q.get()
            if item is None:
                return
            audio, done = item
            if self.failed:
                done(None, None, self.failed)
                continue
            try:
                p, ms = self.model.score(audio)
                done(p, ms, None)
            except Exception as exc:
                done(None, None, f"{type(exc).__name__}: {exc}"[:200])


_shadow: Optional[ShadowScorer] = None
_lock = threading.Lock()


def shadow() -> Optional[ShadowScorer]:
    """The shared scorer, started on first use; None when SMART_TURN is off."""
    global _shadow
    if mode() == "off":
        return None
    with _lock:
        if _shadow is None:
            _shadow = ShadowScorer()
            _shadow.start()
        return _shadow


def mode() -> str:
    m = str(getattr(config, "SMART_TURN", "off") or "off").lower()
    return m if m in ("off", "shadow", "on") else "off"


def usable(scorer) -> bool:
    """N2: the scorer can decide right now (loaded, not failed). A scorer still
    loading or broken → the silence rule decides that turn."""
    if scorer is None or getattr(scorer, "failed", None):
        return False
    ready = getattr(scorer, "ready", None)
    return True if ready is None else bool(ready.is_set())


# ---------------------------------------------------------------- pause log
class PauseLog:
    """Per-VadWorker bookkeeping for turnend.jsonl (all times in VAD frames, 32 ms).

    A *pause* opens when silence inside an utterance reaches VAD_STOP_MS (200).
    It is scored in the background, and closes as one of:
      continued — he spoke again before the silence rule ended the turn (gap_ms)
      ended     — the silence rule ended the turn; then watched RESUME_MS (2 s):
                  resumed = he started talking again inside that window
                  (= the rule cut him mid-thought), resume_ms = how soon
      max_len   — the 30 s cap ended it
    One row per pause is written once both the score and the outcome are in.
    """

    def __init__(self, write: Callable[[dict], None], speaking: Optional[Callable[[], bool]] = None):
        self.write = write
        self.speaking = speaking
        self._lock = threading.Lock()
        self.open: Optional[dict] = None      # pause inside the current utterance
        self.ended: Optional[dict] = None     # last ended turn, waiting out the 2 s window

    @staticmethod
    def frames(ms: float) -> int:
        return max(1, int(round(ms / 32.0)))

    def on_pause(self, fno: int, buf: list, speech_frames: int, scorer: Optional[ShadowScorer],
                 listener: Optional[Callable] = None) -> Optional[dict]:
        """Opens + scores a pause. `listener(p, err)` (N2) hears the score on the scorer thread."""
        if scorer is None or self.open is not None:
            return None
        try:
            ora = bool(self.speaking()) if self.speaking else None
        except Exception:
            ora = None
        audio = np.concatenate(buf[-(WINDOW_S * SR // 512 + 1):]) if buf else np.zeros(0, np.float32)
        rec = {"fno": fno, "utt_ms": int(len(buf) * 32), "speech_ms": int(speech_frames * 32),
               "at_ms": int(config.VAD_STOP_MS), "rule_ms": int(config.VAD_SILENCE_MS),
               "ora_speaking": ora, "mode": mode(), "_scored": False, "_closed": False, "_cb": listener}
        self.open = rec
        scorer.submit(audio, lambda p, ms, err, r=rec: self._scored(r, p, ms, err))
        return rec

    def rescore(self, rec: dict, buf: list, scorer, listener: Callable) -> None:
        """N2: second look at a longer silence (p2 on the same row)."""
        audio = np.concatenate(buf[-(WINDOW_S * SR // 512 + 1):]) if buf else np.zeros(0, np.float32)

        def done(p, ms, err, r=rec):
            r["p2"] = None if p is None else round(p, 3)
            try:
                listener(p, err)
            except Exception:
                pass
        rec["rescore_at_ms"] = int(config.SMART_TURN_RESCORE_MS)
        scorer.submit(audio, done)

    def on_resume_in_utterance(self, silence_frames: int) -> None:
        rec, self.open = self.open, None
        if rec is not None:
            rec["outcome"] = "continued"
            rec["gap_ms"] = int(silence_frames * 32)
            self._close(rec)

    def on_end(self, fno: int, too_long: bool, kept: bool) -> None:
        rec, self.open = self.open, None
        self._flush_ended(resumed=False)
        if rec is None:
            return
        if too_long:
            rec["outcome"] = "max_len"
            self._close(rec)
            return
        rec["outcome"] = "ended" if kept else "dropped"
        rec["end_fno"] = fno
        if not kept:
            self._close(rec)
            return
        self.ended = rec

    def on_frame(self, fno: int) -> None:
        r = self.ended
        if r is not None and (fno - r["end_fno"]) * 32 > config.SMART_TURN_RESUME_MS:
            self._flush_ended(resumed=False)

    def on_speech_start(self, fno: int, lead_frames: int) -> None:
        r = self.ended
        if r is None:
            return
        start = fno - lead_frames
        gap = (start - r["end_fno"]) * 32
        if gap <= config.SMART_TURN_RESUME_MS:
            self.ended = None
            r["resumed"] = True
            r["resume_ms"] = int(max(0, gap))
            self._close(r)
        else:
            self._flush_ended(resumed=False)

    def flush(self) -> None:
        """Reset / stop: close whatever is open (outcome unknown)."""
        rec, self.open = self.open, None
        if rec is not None:
            rec["outcome"] = "reset"
            self._close(rec)
        self._flush_ended(resumed=None)

    # ---- internals
    def _flush_ended(self, resumed: Optional[bool]) -> None:
        r, self.ended = self.ended, None
        if r is not None:
            r["resumed"] = resumed
            self._close(r)

    def _scored(self, rec: dict, p, ms, err) -> None:
        rec["p"] = None if p is None else round(p, 3)
        rec["score_ms"] = None if ms is None else round(ms, 1)
        if err:
            rec["err"] = err
        cb = rec.get("_cb")
        if cb is not None:
            try:
                cb(p, err)
            except Exception:
                pass
        with self._lock:
            rec["_scored"] = True
            go = rec["_closed"]
        if go:
            self._emit(rec)

    def _close(self, rec: dict) -> None:
        with self._lock:
            rec["_closed"] = True
            go = rec["_scored"]
        if go:
            self._emit(rec)

    def _emit(self, rec: dict) -> None:
        row = {k: v for k, v in rec.items() if not k.startswith("_") and k not in ("fno", "end_fno")}
        p = row.get("p")
        if p is not None:
            row["would"] = "end" if p >= config.SMART_TURN_THRESHOLD else "wait"
        try:
            self.write(row)
        except Exception as exc:
            log.debug("turnend row failed: %s", exc)


def describe(row: dict) -> str:
    """One app.log line per pause."""
    p = row.get("p")
    head = (f"smart turn: p={p:.2f} ({row.get('score_ms', 0):.0f} ms)" if p is not None
            else f"smart turn: no score ({row.get('err', '?')})")
    tail = f" at {row.get('at_ms')} ms silence after {row.get('utt_ms', 0) / 1000:.1f} s"
    if p is not None:
        tail += f" → {'said' if row.get('decided') else 'would'} {row['would']}"
    o = row.get("outcome")
    who = "turn" if row.get("decided") else "rule"
    if o == "continued":
        tail += f" · {who}: he went on after {row.get('gap_ms')} ms"
    elif o == "ended":
        r = row.get("resumed")
        tail += (f" · {who}: ended, he spoke again {row.get('resume_ms')} ms later (cut mid-thought?)" if r
                 else f" · {who}: ended, he stayed quiet" if r is False else f" · {who}: ended")
    else:
        tail += f" · {who}: {o}"
    if row.get("ora_speaking"):
        tail += " · ORA was speaking"
    if row.get("decided"):
        by = {"smart": "Smart Turn", "rescore": f"re-score p={row.get('p2')}", "max_wait": "max wait",
              "rule": "silence rule (scorer not ready)"}.get(row["decided"], row["decided"])
        tail += f" · ON: ended at {row.get('end_ms')} ms by {by}"
    return head + tail
