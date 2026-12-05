"""
A11.2 work mode — swap the 16 GB card from "voice" to "one big model".

Voice mode (normal): live brain (~9B) + Whisper + Chatterbox share the GPU.
Work mode: the voice parks on the CPU (A8 tts.park), the brain's server (Ollama or
LM Studio — A18) unloads the live brain and loads the work model (Ollama:
OLLAMA_WORK_MODEL "qwen3.6:35b"; LM Studio: the first downloaded key containing
WORK_MODEL "35b-a3b"), and llm.model() is pinned to it. Replies are text.

enter()/leave() never leave ORA half-switched: any failure rolls back to
voice mode. One state for the whole process (the GPU is shared by all tabs).
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Optional

from . import config

log = logging.getLogger("ora.work")

_LEAD = r"^\s*(?:(?:ok(?:ay)?|hey|ora|please|so|alright)[\s,]+)*"
_TAIL = r"(?:[\s,]+(?:please|now|ora))*[\s.!?]*$"
_ON = re.compile(_LEAD + r"(?:(?:switch|go|change|get)\s+(?:in)?to\s+|enter\s+|start\s+|turn\s+on\s+|let'?s\s+(?:do\s+)?)?"
                 r"work\s*mode" + _TAIL, re.I)
_OFF = re.compile(_LEAD + r"(?:(?:(?:switch|go|change|get)\s+(?:back\s+)?(?:in)?to\s+|back\s+to\s+)voice(?:\s*mode)?|voice\s*mode"
                  r"|(?:exit|leave|stop|end|quit|turn\s+off)\s+(?:the\s+)?work\s*mode)" + _TAIL, re.I)


def parse(text: str) -> Optional[str]:
    """"on" for "work mode" / "switch to work mode", "off" for "voice mode" /
    "exit work mode" / "back to voice", else None. Whole-utterance only, so a
    sentence that merely mentions work mode is a normal question."""
    t = (text or "").strip()
    if not t or len(t) > 60:
        return None
    if _OFF.match(t):
        return "off"
    if _ON.match(t):
        return "on"
    return None


def pick_model(keys: list[str], want: str) -> str:
    """First key containing `want` (case-insensitive); an exact key wins."""
    w = (want or "").strip().lower()
    if not w:
        return ""
    for k in keys:
        if k.lower() == w:
            return k
    for k in keys:
        if w in k.lower():
            return k
    return ""


def wanted_model(llm=None) -> str:
    """A18 R2: each backend keeps its own work model setting — Ollama: OLLAMA_WORK_MODEL,
    LM Studio: WORK_MODEL. Goes by the brain actually serving (its `key`); a client with no
    key is a pre-A18 LM Studio one; no client at all → LLM_BACKEND."""
    if llm is not None:
        key = str(getattr(llm, "key", "") or "lmstudio")
    else:
        key = str(getattr(config, "LLM_BACKEND", "ollama") or "ollama").lower().replace(" ", "")
    if key == "ollama":
        return str(getattr(config, "OLLAMA_WORK_MODEL", "") or "")
    return str(config.WORK_MODEL or "")


class WorkMode:
    def __init__(self, engines: Any):
        self.e = engines                  # llm / tts read live: the voice worker can be replaced
        self.active = False
        self.busy = False                 # switching right now
        self.model = ""
        self.since = 0.0
        self.restore: list[dict] = []     # LM Studio instances unloaded on the way in
        self.parked = False
        self.lock = asyncio.Lock()
        self.on_give_up = None            # A15.1: async fn(error) — the load hit its deadline; called before the rollback

    @property
    def llm(self):
        return self.e.llm

    @property
    def tts(self):
        return self.e.tts

    def server(self) -> str:
        """"Ollama" / "LM Studio" — whichever runs the brain (A18)."""
        from .llm import server_name
        return server_name(self.llm)

    def _on_ollama(self) -> bool:
        return str(getattr(self.llm, "key", "") or "") == "ollama"

    def status(self) -> dict:
        return {"on": self.active, "busy": self.busy, "model": self.model,
                "since": self.since or None}

    async def enter(self) -> dict:
        """→ {"ok", "model", "ms", "load_ms"} or {"ok": False, "error"} (voice mode kept)."""
        async with self.lock:
            if self.active:
                return {"ok": True, "model": self.model, "ms": 0.0, "load_ms": 0.0, "already": True}
            self.busy = True
            t0 = time.time()
            try:
                srv, want = self.server(), wanted_model(self.llm)
                found = await self.llm.downloaded()
                if found is None:
                    return {"ok": False, "error": ("Ollama isn't answering." if self._on_ollama() else
                                                   "LM Studio's model API isn't reachable (needs LM Studio 0.4 or newer, server running).")}
                key = pick_model([m["key"] for m in found], want)
                if not key:
                    hint = f" — in a terminal: ollama pull {want}" if self._on_ollama() and want else ""
                    return {"ok": False, "error": f"No model matching “{want}” is downloaded in {srv}{hint}."}
                p = await self.tts.park(True, owner="work")
                self.parked = bool(p.get("ok"))
                if not self.parked:
                    log.warning("work mode: voice not parked (%s) — loading anyway", p.get("error"))
                r = await self.llm.unload_all()
                if not r.get("ok"):
                    await self._rollback([])
                    return {"ok": False, "error": f"Couldn't unload the voice brain: {r.get('error')}"}
                unloaded = r.get("unloaded", [])
                ld = await self.llm.load(key, context_length=config.WORK_CONTEXT, timeout=float(config.WORK_LOAD_TIMEOUT_S))
                if not ld.get("ok") and "timeout" in str(ld.get("error", "")).lower():
                    ld["error"] = f"no answer within {float(config.WORK_LOAD_TIMEOUT_S):.0f} s"
                if not ld.get("ok"):
                    if self.on_give_up is not None:
                        try:
                            await self.on_give_up(ld.get("error") or "")
                        except Exception:
                            log.exception("work mode: give-up notice failed")
                    back = await self._rollback(unloaded)
                    return {"ok": False, "error": f"{srv} couldn't load {key}: {ld.get('error')}" + (f" — and {back}" if back else "")}
                self.restore = unloaded
                self.llm.pin = key
                self.model = key
                self.active = True
                self.since = time.time()
                ms = (time.time() - t0) * 1000.0
                log.info("work mode: on in %.0f ms — voice parked: %s, unloaded: %s, loaded %s (ctx %d) in %.0f ms",
                         ms, self.parked, ", ".join(i["model"] for i in unloaded) or "none", key,
                         config.WORK_CONTEXT, ld["ms"])
                return {"ok": True, "model": key, "ms": ms, "load_ms": ld["ms"]}
            finally:
                self.busy = False

    async def leave(self, reason: str = "asked") -> dict:
        """→ {"ok", "ms", "restored": [...]} — voice mode always ends up active."""
        async with self.lock:
            if not self.active:
                return {"ok": True, "ms": 0.0, "restored": [], "already": True}
            self.busy = True
            t0 = time.time()
            err = ""
            try:
                r = await self.llm.unload_all()
                if not r.get("ok"):
                    err = f"unload: {r.get('error')}"
                self.llm.pin = ""
                self.active = False
                self.model = ""
                restored = [i["model"] for i in self.restore]
                e2 = await self._rollback(self.restore)
                try:
                    self.e.vision_warm = ""          # A12: the reloaded live brain's vision encoder is cold again
                except Exception:
                    pass
                err = err or e2
                self.restore = []
                ms = (time.time() - t0) * 1000.0
                log.info("work mode: off (%s) in %.0f ms — reloaded: %s%s", reason, ms,
                         ", ".join(restored) or "nothing", f" — {err}" if err else "")
                res = {"ok": not err, "ms": ms, "restored": restored}
                if err:
                    res["error"] = err
                return res
            finally:
                self.busy = False

    async def shutdown(self, timeout: float = 45.0) -> None:
        """ORA is closing in work mode: give LM Studio back the live brain so the
        next launch doesn't boot on the big model. The voice is stopping anyway."""
        if not self.active:
            return
        async def go():
            await self.llm.unload_all()
            self.llm.pin = ""
            if self.restore:
                await self.llm.reload(self.restore)
            elif self._on_ollama():
                await self.llm.warm(why="work mode off")
        try:
            await asyncio.wait_for(go(), timeout)
            log.info("work mode: off (shutdown) — %s has %s again", self.server(),
                     ", ".join(i["model"] for i in self.restore) or "nothing loaded")
        except Exception as exc:
            log.warning("work mode: shutdown restore failed: %s", str(exc)[:160] or type(exc).__name__)
        self.active, self.llm.pin = False, ""

    async def _rollback(self, instances: list[dict]) -> str:
        """Voice first (ORA can talk again sooner), then the live brain. Returns an error or ''."""
        err = ""
        if self.parked:
            p = await self.tts.park(False, owner="work")
            if not p.get("ok"):
                err = f"voice restore: {p.get('error')}"
                log.error("work mode: %s", err)
            self.parked = False
        if instances:
            # 2026-10-12 20:08: the 35B load timed out, LM Studio was still busy with it, and the one
            # reload of the 9B failed → ORA sat with no model. Clear what's half-loaded, retry, verify.
            want = {i["model"] for i in instances}
            ok = False
            last = ""
            for attempt in range(1, 4):
                r = await self.llm.reload(instances, timeout=float(getattr(config, "WORK_RELOAD_TIMEOUT_S", 60.0)))
                if r.get("ok"):
                    ok = True
                    break
                last = r.get("error") or "unknown error"
                log.warning("work mode: live brain reload attempt %d failed: %s", attempt, last)
                await asyncio.sleep(float(getattr(config, "WORK_RELOAD_RETRY_S", 5.0)))
                loaded = await self.llm.loaded_instances() or []
                if want <= {i["model"] for i in loaded}:
                    ok = True                                 # LM Studio finished it anyway
                    break
                if any(i["model"] not in want for i in loaded):
                    await self.llm.unload_all()               # the work model, half-loaded, is in the way
            if ok:
                log.info("work mode: live brain back: %s", ", ".join(sorted(want)))
            else:
                err = err or f"your chat model ({', '.join(sorted(want))}) didn't come back: {last} — load it in {self.server()}"
                log.error("work mode: live brain reload failed after 3 tries: %s", last)
        elif self._on_ollama() and not self.llm.pin:
            # A18 R2: nothing was loaded on the way in (or the pin is gone) — Ollama still gets
            # the live brain back, never "nothing loaded" after work mode.
            w = await self.llm.warm(why="work mode off")
            if not w.get("ok"):
                err = err or f"your chat model didn't come back: {w.get('error')}"
                log.error("work mode: live brain warm failed: %s", w.get("error"))
        try:
            await self.llm.probe()
        except Exception:
            pass
        return err
