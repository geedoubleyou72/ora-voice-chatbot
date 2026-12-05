"""Work mode: the heavy local model, voice parked (A11).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import asyncio
import logging
import time
import numpy as np
from .. import config, workmode
from .base import Turn, _CANCEL

log = logging.getLogger("ora.session")


class WorkMixin:
    def _work(self):
        return getattr(self.e, "work", None)

    def working(self) -> bool:
        """A11: work mode is on, or a switch is in progress (the voice may be parked)."""
        w = self._work()
        return bool(w is not None and (w.active or w.busy))

    # ------------------------------------------------------------ work mode (A11)
    async def _work_broadcast(self, obj: dict) -> None:
        """Every open tab follows the switch (the GPU is shared)."""
        for s in list(self.e.sessions.values()) or [self]:
            try:
                await s.send_json({"type": "work_mode", **obj})
            except Exception:
                pass

    async def _work_switch(self, turn: Turn, on: bool) -> None:
        if on:
            log.info("turn %d work mode requested: %r", turn.id, turn.user_text[:60])
            await self._speak(turn, "Switching to work mode.")
            await self._finish(turn, log_memory=False)       # the line plays out before the voice parks
            self._fire(self._enter_work())
        else:
            log.info("turn %d voice mode requested: %r", turn.id, turn.user_text[:60])
            turn.work = True
            turn.llm_done = True
            turn.maybe_complete()
            await self._finish(turn, log_memory=False)
            self._fire(self._leave_work())

    async def _work_give_up(self, error: str) -> None:
        """A15.1: the work model's load failed or hit its deadline — say so now, before the
        (possibly slow) rollback, instead of after it."""
        line = config.WORK_GIVE_UP_LINE if "no answer within" in (error or "") else config.WORK_LOAD_FAIL_LINE
        log.info("work mode: load gave up (%s) — telling Grant before the rollback", (error or "?")[:120])
        await self._work_broadcast({"on": False, "phase": "switching", "why": "gave_up", "error": error})
        if line and self.turn is None and not self.closed:
            self._work_said_give_up = True
            await self.start_turn(speak_only=line)

    async def _work_busy_line(self, turn: Turn) -> bool:
        """A15.1: a line heard mid-switch gets a spoken "one moment" — pre-rendered audio only,
        so the parked voice is never woken while the big model loads. True = spoken (turn finished)."""
        line = (config.WORK_BUSY_LINE or "").strip()
        cached = self.e.tts.cached_line(line) if line and hasattr(self.e.tts, "cached_line") else None
        now = time.time()
        if not cached or now - getattr(self, "_work_busy_at", 0.0) < float(config.WORK_BUSY_LINE_GAP_S):
            return False
        self._work_busy_at = now
        log.info("turn %d heard mid-switch: %r — said the busy line", turn.id, (turn.user_text or "")[:60])
        await self._play_prerendered(turn, line, *cached)
        await self._finish(turn, log_memory=False)
        return True

    async def _enter_work(self) -> None:
        w = self._work()
        await self._work_broadcast({"on": True, "phase": "switching", "model": config.WORK_MODEL})
        self._work_said_give_up = False
        w.on_give_up = self._work_give_up
        try:
            r = await w.enter()
        except Exception as exc:
            log.exception("work mode: enter failed")
            r = {"ok": False, "error": str(exc)[:200] or type(exc).__name__}
            if w.active:
                await w.leave("enter error")
        if r.get("ok"):
            await self._work_broadcast({"on": True, "phase": "on", "model": r.get("model"),
                                        "load_s": round(r.get("ms", 0.0) / 1000.0, 1)})
            self.last_activity = time.time()
            return
        log.warning("work mode: not started — %s", r.get("error"))
        await self._work_broadcast({"on": False, "phase": "failed", "error": r.get("error", "")})
        await self.notice(f"Work mode didn't start: {r.get('error', 'unknown error')}", "error")
        if self.turn is None and not self.closed and not self._work_said_give_up:
            await self.start_turn(speak_only="I couldn't load the work model, so I'm staying in voice mode.")

    async def _leave_work(self, reason: str = "asked") -> None:
        w = self._work()
        await self._work_broadcast({"on": False, "phase": "switching"})
        try:
            r = await w.leave(reason)
        except Exception as exc:
            log.exception("work mode: leave failed")
            r = {"ok": False, "error": str(exc)[:200] or type(exc).__name__}
        await self._work_broadcast({"on": False, "phase": "off", "load_s": round(r.get("ms", 0.0) / 1000.0, 1),
                                    **({"error": r["error"]} if r.get("error") else {})})
        if r.get("error"):
            await self.notice(f"Back in voice mode, but: {r['error']}", "warn")
        self.last_activity = time.time()
        if self.turn is None and not self.closed:
            await self.start_turn(speak_only="Voice mode. I'm back.")

    async def _heard_during_work(self, audio: np.ndarray) -> None:
        """Speech while a work reply streams: only "stop" and "voice mode" act."""
        try:
            text = await self.e.stt.transcribe(audio)
        except Exception:
            return
        t = self.turn
        if not text or t is None:
            return
        if workmode.parse(text) == "off":
            await self.abort_turn("voice mode")
            await self.start_turn(text=text)
        elif _CANCEL.match(text):
            await self.abort_turn("stop")
        else:
            log.info("work mode: heard %r while turn %d streams — ignored", text[:60], t.id)
            await self.notice("Still answering — say “stop” to cut it, or wait for it to finish.")

    def _work_cut(self, raw: str) -> None:
        """A cut-off work reply: keep what arrived (marked) so the history stays user/assistant pairs."""
        if not self.work_history or self.work_history[-1].get("role") != "user":
            return
        if raw.strip():
            self.work_history.append({"role": "assistant", "content": raw.strip() + "\n\n[cut off]"})
        else:
            self.work_history.pop()

    async def _work_turn(self, turn: Turn, text: str) -> None:
        """One work-mode exchange: work model, own history, text only (no TTS)."""
        turn.work = True
        self.work_history.append({"role": "user", "content": text})
        keep = max(1, config.WORK_HISTORY_TURNS) * 2
        if len(self.work_history) > keep:
            self.work_history = self.work_history[-keep:]
            while self.work_history and self.work_history[0]["role"] != "user":
                self.work_history.pop(0)
        messages = [{"role": "system", "content": config.WORK_SYSTEM_PROMPT}] + self.work_history
        raw, think, sent = "", 0, -1
        try:
            async for ev in self.e.llm.stream_events(messages, max_tokens=config.WORK_MAX_TOKENS,
                                                     temperature=config.WORK_TEMPERATURE, reasoning=True):
                if turn.cancelled:
                    break
                if ev[0] == "think":
                    think += len(ev[1])
                    if sent < 0 or think - sent >= 400:
                        sent = think
                        await self.send_json({"type": "work_think", "turn": turn.id, "chars": think})
                elif ev[0] == "text":
                    if turn.ttft_ms is None:
                        turn.ttft_ms = turn.ms()
                    raw += ev[1]
                    await self.send_json({"type": "token", "turn": turn.id, "text": ev[1]})
        except asyncio.CancelledError:                 # stop / voice mode / disconnect
            self._work_cut(raw)
            raise
        except Exception as exc:
            if self.work_history and self.work_history[-1].get("role") == "user":
                self.work_history.pop()
            if turn.cancelled:
                return
            log.warning("turn %d work model error: %s", turn.id, exc)
            await self.notice(f"The work model stopped answering: {str(exc)[:200]}", "error")
            turn.llm_done = True
            turn.maybe_complete()
            await self._finish(turn, log_memory=False)
            return
        if turn.cancelled:
            self._work_cut(raw)
            return
        turn.reply = raw.strip()
        turn.llm_done = True
        turn.maybe_complete()
        if turn.reply:
            self.work_history.append({"role": "assistant", "content": turn.reply})
        else:
            self.work_history.pop()
            await self.notice("The work model returned an empty answer.", "warn")
        log.info("turn %d work reply: %d chars, %d chars of reasoning, first token %s ms (%s)", turn.id,
                 len(turn.reply), think, None if turn.ttft_ms is None else round(turn.ttft_ms), self.e.llm.model())
        await self._finish(turn, log_memory=bool(turn.reply))

    async def set_work(self, on: bool) -> None:
        """A11: the work-mode switch in the UI — same path as saying "work mode" / "voice mode"."""
        w = self._work()
        if w is None or w.busy:
            return
        if on == w.active:
            await self.send_json({"type": "work_mode", "on": w.active, "phase": "on" if w.active else "off",
                                  "model": w.model, "quiet": True})
            return
        self.last_activity = time.time()
        log.info("work mode switch: %s (UI)", "on" if on else "off")
        await self.start_turn(text="work mode" if on else "voice mode")
