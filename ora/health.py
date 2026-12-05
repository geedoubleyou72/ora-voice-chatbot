"""
Cheap, non-blocking health: VRAM through torch (no nvidia-smi subprocess),
LM Studio reachability through the pooled client, worker liveness.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from . import config

log = logging.getLogger("ora.health")


class Health:
    def __init__(self, llm, tts, stt):
        self.llm = llm
        self.tts = tts
        self.stt = stt
        self.gpu: dict = {}
        self.llm_state: dict = {"ok": None, "model": "", "models": []}
        self._task: Optional[asyncio.Task] = None
        self._last_llm = 0.0
        self.listeners: set = set()      # sessions to push to
        self.boot_s: Optional[float] = None
        self.ready = False
        self.stage = "starting"
        self.error = ""
        self.t0 = time.time()
        self.watchdog = None

    def gpu_snapshot(self) -> dict:
        try:
            import torch
            if not torch.cuda.is_available():
                return {"ok": False, "name": "cpu"}
            free, total = torch.cuda.mem_get_info(0)
            return {"ok": True, "name": torch.cuda.get_device_name(0),
                    "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2),
                    "used_gb": round((total - free) / 2**30, 2)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:80]}

    def payload(self) -> dict:
        return {
            "ready": self.ready,
            "stage": self.stage,
            "error": self.error,
            "elapsed_s": round(time.time() - self.t0, 1),
            "boot_s": self.boot_s,
            "gpu": self.gpu,
            "llm": self.llm_state,
            "stt": {"model": self.stt.model_name, "device": self.stt.device, "compute": self.stt.compute},
            "tts": {"engine": self.tts.engine, "alive": self.tts.alive(), "ready": self.tts.ready.is_set(),
                    "sr": self.tts.sr, "voice": self.tts.voice_path, "voice_ok": self.tts.voice_ok,
                    "voice_error": self.tts.voice_error, "restarts": self.tts.restarts,
                    "crashes": list(getattr(self.tts, "crashes", [])), "swapping": getattr(self.tts, "swapping", ""),
                    "swap_error": getattr(self.tts, "swap_error", None), "gave_up": self.tts.restarts > 3 and not self.tts.alive(),
                    "error": self.tts.load_error},
            "version": config.VERSION,
            "watchdog": self.watchdog.payload() if self.watchdog else None,
            "speaker": self.speaker.status() if getattr(self, "speaker", None) else None,
            "claude": self._claude(),
        }

    def _claude(self):
        fn = getattr(self, "claude_status", None)
        if not fn:
            return None
        try:
            return fn()
        except Exception:
            return None

    async def refresh(self, *, force_llm: bool = False) -> dict:
        loop = asyncio.get_running_loop()
        self.gpu = await loop.run_in_executor(None, self.gpu_snapshot)
        now = time.time()
        if force_llm or now - self._last_llm >= config.LLM_PROBE_INTERVAL_S:
            self._last_llm = now
            self.llm_state = await self.llm.probe()
        return self.payload()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop(), name="ora-health")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                busy = any(getattr(s, "turn", None) is not None for s in list(self.listeners))
                if self.listeners and not busy:          # A4 O2: never probe GPU/LM Studio mid-turn
                    p = await self.refresh()
                    for s in list(self.listeners):
                        try:
                            await s.send_json({"type": "health", **p})
                        except Exception:
                            self.listeners.discard(s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("health loop: %s", exc)
            await asyncio.sleep(config.HEALTH_INTERVAL_S)
