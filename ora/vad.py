"""
Silero VAD on its own thread.

The browser sends 512-sample int16 frames (32 ms @ 16 kHz). Frames land in a
queue; this thread runs Silero on each one and assembles utterances. It never
touches the event loop directly — every result goes back through
`loop.call_soon_threadsafe`, so the loop only ever sees three events:

    on_speech_start(consecutive_frames)   — first frames of a new utterance
    on_utterance(float32 audio)           — a finished turn, preroll included
    on_level(prob, rms)                   — throttled meter for the UI

Keeping this off the loop is what makes barge-in detection immune to whatever
the LLM stream or the metrics writer are doing at that instant.

A17 N2 — end of turn with SMART_TURN = "on" (ORA quiet, scorer loaded):
  200 ms silence → Smart Turn scores the utterance; p ≥ threshold → the turn ends.
  Low p → keep listening (he may go on); at SMART_TURN_RESCORE_MS one more score;
  SMART_TURN_MAX_WAIT_MS of silence ends it regardless. While ORA speaks (barge-in),
  in "off"/"shadow", or while the scorer is loading/broken → VAD_SILENCE_MS decides.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import queue
import threading
from typing import Callable, Optional

import numpy as np

from . import config, smartturn
from . import log as logmod

log = logging.getLogger("ora.vad")


class Silero:
    def __init__(self):
        self.model = None
        self._torch = None

    def load(self) -> None:
        import torch
        from silero_vad import load_silero_vad
        torch.set_num_threads(1)
        self._torch = torch
        self.model = load_silero_vad()
        log.info("VAD: silero ready")

    def reset(self) -> None:
        try:
            self.model.reset_states()
        except Exception:
            pass

    def fork(self) -> "Silero":
        """O4 #9: Silero is stateful (RNN context between frames). One model shared by two
        tabs' VAD threads mixed their audio histories → wrong speech probabilities. Each
        VadWorker gets its own instance (≈2 MB, loaded on the VAD thread, off the loop)."""
        if self.model is None:
            return self
        from silero_vad import load_silero_vad
        s = Silero()
        s._torch = self._torch
        s.model = load_silero_vad()
        return s

    def prob(self, frame_f32: np.ndarray) -> float:
        t = self._torch.from_numpy(frame_f32)
        with self._torch.inference_mode():
            return float(self.model(t, config.SAMPLE_RATE).item())


class VadWorker(threading.Thread):
    """One per client session. Feed int16 bytes; get callbacks on the loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop, vad: Silero,
                 on_speech_start: Callable[[int], None],
                 on_utterance: Callable[[np.ndarray], None],
                 on_level: Optional[Callable[[float, float], None]] = None,
                 speaking: Optional[Callable[[], bool]] = None):
        super().__init__(name="ora-vad", daemon=True)
        self.loop = loop
        self.vad = vad
        self.on_speech_start = on_speech_start
        self.on_utterance = on_utterance
        self.on_level = on_level
        self.q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=400)
        self.enabled = True          # mic muted → frames dropped
        self._stop = threading.Event()
        self._forked = False
        self._fno = 0                    # A17: frames seen (32 ms each) — the pause log's clock
        self._pauses = smartturn.PauseLog(self._turnend_row, speaking)
        self._reset_state(model=False)   # the shared model belongs to nobody — never reset it here

    # ---- state -------------------------------------------------------------
    def _reset_state(self, model: bool = True) -> None:
        self.in_speech = False
        self.speech_frames = 0
        self.silence_frames = 0
        self.run_frames = 0
        self.buf: list[np.ndarray] = []
        preroll_frames = max(1, int(config.VAD_PREROLL_MS / 32))
        self.preroll: collections.deque = collections.deque(maxlen=preroll_frames)
        self._last_level = 0.0
        self._started_notified = False
        self._dec: Optional[dict] = None     # N2: live end-of-turn decision for the pause in progress
        self._pauses.flush()
        if model:
            self.vad.reset()

    def _own_model(self) -> None:
        """O4 #9: swap the shared model for this session's own copy (on this thread)."""
        if self._forked:
            return
        self._forked = True
        fork = getattr(self.vad, "fork", None)
        if fork is None:
            return
        try:
            self.vad = fork()
            self.vad.reset()
        except Exception as exc:
            log.warning("VAD: own model failed (%s) — sharing the boot model", exc)

    def reset(self) -> None:
        self.q.put(b"")     # in-band reset marker

    def feed(self, pcm: bytes) -> None:
        if not self.enabled:
            return
        try:
            self.q.put_nowait(pcm)
        except queue.Full:
            # 12+ seconds behind — something is very wrong; drop oldest
            try:
                self.q.get_nowait()
                self.q.put_nowait(pcm)
            except Exception:
                pass

    def snapshot(self) -> np.ndarray:
        """Audio of the utterance in progress (preroll included); empty if none."""
        if not self.in_speech:
            return np.zeros(0, np.float32)
        b = list(self.buf)
        return np.concatenate(b) if b else np.zeros(0, np.float32)

    def stop(self) -> None:
        self._stop.set()
        self.q.put(None)

    # ---- loop --------------------------------------------------------------
    def _turnend_row(self, row: dict) -> None:
        """A17 N0: one Smart Turn shadow row per pause (scorer or VAD thread)."""
        logmod.jsonl("turnend", row)
        log.info("%s", smartturn.describe(row))

    def run(self) -> None:
        self._own_model()
        try:
            smartturn.shadow()           # A17: start loading Smart Turn now so the first pause is scored warm
        except Exception as exc:
            log.warning("smart turn: could not start (%s)", exc)
        frame_len = config.VAD_FRAME
        pending = np.zeros(0, dtype=np.int16)
        while not self._stop.is_set():
            item = self.q.get()
            if item is None:
                break
            if item == b"":
                self._reset_state()
                pending = np.zeros(0, dtype=np.int16)
                continue
            a = np.frombuffer(item, dtype=np.int16)
            if pending.size:
                a = np.concatenate([pending, a])
            n = (a.size // frame_len) * frame_len
            for i in range(0, n, frame_len):
                self._frame(a[i:i + frame_len])
            pending = a[n:].copy()
        self._pauses.flush()

    def _post(self, fn, *args) -> None:
        try:
            self.loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass    # loop closed

    # ---- A17 N2 end of turn ------------------------------------------------
    def _live(self, scorer) -> bool:
        """Smart Turn decides this pause: mode on, scorer ready, ORA quiet."""
        if smartturn.mode() != "on" or not smartturn.usable(scorer):
            return False
        sp = self._pauses.speaking
        try:
            return not (sp and sp())
        except Exception:
            return True

    @staticmethod
    def _hear(dec: dict, key: str):
        def cb(p, err):                       # scorer thread → plain assignments the VAD thread reads
            if err or p is None:
                dec["err"] = err or "no score"
            dec[key] = p
        return cb

    def _smart_end(self, scorer) -> Optional[str]:
        """Silent frame inside a live pause → why the turn ends now
        ("smart" | "rescore" | "max_wait" | "rule" = scorer failed) or None (keep listening)."""
        d = self._dec
        s = self.silence_frames
        silence_limit = max(1, int(config.VAD_SILENCE_MS / 32))
        th = config.SMART_TURN_THRESHOLD
        if (not d.get("rescored") and d.get("p1") is not None
                and s >= smartturn.PauseLog.frames(config.SMART_TURN_RESCORE_MS)):
            d["rescored"] = True
            rec = d.get("rec")
            if rec is not None:
                self._pauses.rescore(rec, self.buf, scorer, self._hear(d, "p2"))
        if d.get("p1") is not None and d["p1"] >= th:
            return "smart"
        if d.get("p2") is not None and d["p2"] >= th:
            return "rescore"
        if d.get("err"):
            return "rule" if s >= silence_limit else None
        if s >= smartturn.PauseLog.frames(config.SMART_TURN_MAX_WAIT_MS):
            return "max_wait"
        return None

    def _frame(self, f_i16: np.ndarray) -> None:
        f = f_i16.astype(np.float32) / 32768.0
        try:
            p = self.vad.prob(f)
        except Exception as exc:
            log.warning("VAD error: %s", exc)
            return
        self._fno += 1
        self._pauses.on_frame(self._fno)
        rms = float(np.sqrt(np.mean(f * f))) if f.size else 0.0
        if self.on_level:
            lvl = max(p, rms * 4.0)
            if abs(lvl - self._last_level) > 0.03 or self.in_speech:
                self._last_level = lvl
                self._post(self.on_level, p, rms)

        speech = p >= config.VAD_THRESHOLD
        silence_limit = max(1, int(config.VAD_SILENCE_MS / 32))
        min_speech = max(1, int(config.VAD_MIN_SPEECH_MS / 32))
        max_frames = int(config.VAD_MAX_UTTERANCE_S * 1000 / 32)

        if not self.in_speech:
            self.preroll.append(f)
            if speech:
                self.run_frames += 1
                if self.run_frames >= 2:          # two frames = 64 ms of speech
                    self.in_speech = True
                    self.buf = list(self.preroll)
                    self.speech_frames = self.run_frames
                    self.silence_frames = 0
                    self._started_notified = False
                    self._pauses.on_speech_start(self._fno, self.run_frames)
            else:
                self.run_frames = 0
            return

        # in speech
        self.buf.append(f)
        if speech:
            self.speech_frames += 1
            if self.silence_frames and self._pauses.open is not None:
                self._pauses.on_resume_in_utterance(self.silence_frames)
            self.silence_frames = 0
            if (not self._started_notified
                    and self.speech_frames >= config.BARGE_IN_FRAMES):
                self._started_notified = True
                self._post(self.on_speech_start, self.speech_frames)
        else:
            self.silence_frames += 1
            if (self.silence_frames == smartturn.PauseLog.frames(config.VAD_STOP_MS)
                    and self.speech_frames >= min_speech):
                scorer = smartturn.shadow()
                live = self._live(scorer)
                dec = {"p1": None, "p2": None} if live else None
                rec = self._pauses.on_pause(self._fno, self.buf, self.speech_frames, scorer,
                                            listener=self._hear(dec, "p1") if live else None)
                if live and rec is not None:
                    dec["rec"] = rec
                    self._dec = dec

        why = None
        if self._dec is not None:
            if speech:
                self._dec = None                  # he went on — this pause is over (PauseLog logged it)
            else:
                why = self._smart_end(smartturn.shadow())
            ended = why is not None
        else:
            ended = self.silence_frames >= silence_limit
        too_long = len(self.buf) >= max_frames
        if ended or too_long:
            frames_spoken = self.speech_frames
            if why and self._pauses.open is not None:
                self._pauses.open["decided"] = why
                self._pauses.open["end_ms"] = int(self.silence_frames * 32)
            self._dec = None
            if ended and self._pauses.open is None and frames_spoken >= min_speech:
                # end-of-turn silence set shorter than VAD_STOP_MS — score at the end instead
                self._pauses.on_pause(self._fno, self.buf, frames_spoken, smartturn.shadow())
            self._pauses.on_end(self._fno, too_long and not ended, frames_spoken >= min_speech)
            audio = np.concatenate(self.buf) if self.buf else np.zeros(0, np.float32)
            self.in_speech = False
            self.run_frames = 0
            self.buf = []
            self.vad.reset()
            if frames_spoken >= min_speech:
                if ended and self.silence_frames:
                    # drop most of the trailing silence, keep 80 ms
                    keep = int(config.SAMPLE_RATE * 0.08)
                    cut = self.silence_frames * config.VAD_FRAME - keep
                    if cut > 0:
                        audio = audio[:-cut]
                self._post(self.on_utterance, audio)
            self.silence_frames = 0
