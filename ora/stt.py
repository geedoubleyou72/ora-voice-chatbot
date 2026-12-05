"""
faster-whisper, loaded once, called from a single-worker executor so the
event loop never blocks and two transcriptions never overlap.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time

from typing import Optional

import numpy as np

from . import config

log = logging.getLogger("ora.stt")


def resolve_device(setting: str) -> str:
    s = (setting or "auto").lower()
    if s == "auto":
        s = (config.DEVICE or "auto").lower()
    if s in ("cuda", "cpu"):
        if s == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    return "cpu"
            except Exception:
                return "cpu"
        return s
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Stt:
    def __init__(self):
        self.model = None
        self.device = "cpu"
        self.compute = "int8"
        self.model_name = ""
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ora-stt")

    # ---- load --------------------------------------------------------------
    def load(self) -> None:
        from faster_whisper import WhisperModel
        device = resolve_device(config.WHISPER_DEVICE)
        compute = config.WHISPER_COMPUTE_TYPE
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        if device == "cpu" and compute in ("float16", "int8_float16"):
            log.warning("STT: %s is GPU-only; using int8 on cpu", compute)
            compute = "int8"
        name = config.WHISPER_MODEL
        log.info("STT: loading %s on %s (%s)", name, device, compute)
        t0 = time.time()
        tries = [(device, compute)]
        if device == "cuda" and compute == "float16":
            tries.append(("cuda", "int8_float16"))
        tries.append((device, "float16" if device == "cuda" else "int8"))
        last = None
        for dev, comp in tries:
            try:
                m = WhisperModel(name, device=dev, compute_type=comp)
                with self._lock:
                    self.model, self.device, self.compute, self.model_name = m, dev, comp, name
                log.info("STT: ready in %.1fs (%s/%s)", time.time() - t0, dev, comp)
                return
            except Exception as exc:
                last = exc
                log.warning("STT: %s/%s failed: %s", dev, comp, exc)
        raise RuntimeError(f"STT could not load: {last}")

    def reload(self) -> None:
        self.load()

    # ---- inference ---------------------------------------------------------
    def transcribe_sync(self, audio: np.ndarray) -> str:
        """audio: float32 mono 16 kHz in [-1, 1]."""
        with self._lock:
            m = self.model
        if m is None:
            raise RuntimeError("STT not loaded")
        segments, _ = m.transcribe(
            audio,
            language=config.WHISPER_LANGUAGE or None,
            beam_size=config.WHISPER_BEAM_SIZE,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(s.text.strip() for s in segments).strip()

    async def transcribe(self, audio: np.ndarray) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self.transcribe_sync, audio)

    async def run(self, fn, *args):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, fn, *args)

    # ---- A15 M3: shadow model (comparison only, never used for replies) ---------
    _shadow = None
    _shadow_name = ""
    _shadow_pool = None
    _shadow_failed = ""

    def _load_shadow(self, name: str):
        from faster_whisper import WhisperModel
        t0 = time.time()
        try:
            m = WhisperModel(name, device=self.device, compute_type=self.compute)
        except Exception as exc:
            self._shadow_failed = name
            log.warning("stt shadow: %s didn't load (%s) — comparison off this run", name, str(exc)[:160] or type(exc).__name__)
            return None
        self._shadow, self._shadow_name = m, name
        log.info("stt shadow: %s loaded on %s/%s in %.1fs (comparison only)", name, self.device, self.compute, time.time() - t0)
        return m

    def shadow_sync(self, audio: np.ndarray, main_text: str, main_ms: float) -> Optional[dict]:
        """Transcribe again with STT_SHADOW_MODEL, log both. Runs on its own thread."""
        name = _shadow_name()
        if not name or name == self.model_name or name == self._shadow_failed:
            return None
        m = self._shadow if self._shadow_name == name else self._load_shadow(name)
        if m is None:
            return None
        t0 = time.perf_counter()
        segments, _ = m.transcribe(audio, language=config.WHISPER_LANGUAGE or None, beam_size=config.WHISPER_BEAM_SIZE,
                                   vad_filter=False, condition_on_previous_text=False, without_timestamps=True)
        text = " ".join(x.text.strip() for x in segments).strip()
        ms = (time.perf_counter() - t0) * 1000.0
        same = _norm(text) == _norm(main_text)
        rec = {"secs": round(audio.size / config.SAMPLE_RATE, 2), "main": self.model_name, "main_ms": round(main_ms),
               "main_text": main_text, "shadow": name, "shadow_ms": round(ms), "shadow_text": text, "same": same}
        log.info("stt shadow: %s %.0f ms %r | %s %.0f ms %r%s", self.model_name, main_ms, main_text[:100], name, ms, text[:100],
                 "" if same else "  ← differs")
        try:
            from . import log as logmod
            logmod.jsonl("stt_shadow", rec)
        except Exception:
            pass
        return rec

    def shadow(self, audio: np.ndarray, main_text: str, main_ms: float) -> None:
        """Fire-and-forget; its own single thread so the reply path never waits on it."""
        if not _shadow_name():
            return
        if self._shadow_pool is None:
            self._shadow_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ora-stt-shadow")
        fut = self._shadow_pool.submit(self.shadow_sync, audio, main_text, main_ms)
        fut.add_done_callback(lambda f: f.exception() and log.warning("stt shadow failed: %s", f.exception()))

    def warmup(self) -> None:
        try:
            t0 = time.time()
            self.transcribe_sync(np.zeros(config.SAMPLE_RATE // 2, dtype=np.float32))
            log.info("STT: warm in %.2fs", time.time() - t0)
        except Exception as exc:
            log.warning("STT warmup failed: %s", exc)


def _norm(t: str) -> str:
    import re
    return " ".join(re.findall(r"[a-z0-9']+", (t or "").lower()))


def _shadow_name() -> str:
    n = (getattr(config, "STT_SHADOW_MODEL", "") or "").strip()
    return "" if n.lower() in ("", "off", "none") else n
