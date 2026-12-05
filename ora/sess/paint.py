"""Image generation turns (A8).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import asyncio
import logging
import time
from .. import config
from ..studio import spoken_failure
from .base import QUEUE_MAX, Turn, _CANCEL

log = logging.getLogger("ora.session")


class PaintMixin:
    def _studio(self):
        return getattr(self.e, "studio", None)

    def painting(self) -> bool:
        st = self._studio()
        return bool(st is not None and st.busy())

    # ------------------------------------------------------------ images (A8)
    async def _paint_turn(self, turn: Turn, intent) -> None:
        """Image request: say so, start the job, finish the turn. The job runs on
        the Studio's own task; the voice parks only after this line has rendered."""
        studio = self._studio()
        why_not = studio.check(intent)
        if why_not:
            log.info("turn %d image request refused: %s", turn.id, why_not)
            await self._speak(turn, why_not)
            await self._finish(turn, log_memory=False)
            return
        line = "Changing it now." if intent.kind == "edit" else "Painting now."
        log.info("turn %d image request: %s %r (aspect %s%s)", turn.id, intent.kind, intent.what[:120], intent.aspect,
                 ", follow-up edit" if intent.weak else "")
        self.history.append({"role": "user", "content": turn.user_text})
        reply = {"role": "assistant", "content": line}
        self.history.append(reply)
        await self._speak(turn, line)
        studio.start(self, intent, ready=turn.complete.wait,
                     done=lambda res: self._after_paint(res, intent, reply))
        await self._finish(turn, log_memory=True)

    async def _while_painting(self, turn: Turn, text: str) -> None:
        """Voice is parked: never start a reply. 'Stop' cancels; anything else waits."""
        if _CANCEL.match(text or ""):
            if await self._studio().cancel("voice"):
                await self.notice("Stopping the painting…")
            return
        if len(self.queued) >= QUEUE_MAX:
            self.queued.pop(0)
        self.queued.append(text)
        log.info("turn %d queued while painting (%d waiting): %r", turn.id, len(self.queued), text[:80])
        await self.send_json({"type": "image_queued", "text": text, "waiting": len(self.queued)})
        await self.notice("Painting — I'll answer that right after.")

    async def _after_paint(self, res: dict, intent, reply: dict) -> None:
        """Voice is back: say how it went, then answer what was said meanwhile."""
        if self.closed:
            # O4 #24: the tab was reloaded mid-paint — the new tab is a new Session. Hand
            # "Here it is." + the picture to it instead of a socket that's gone.
            heir = self._heir()
            if heir is None:
                return
            log.info("image %s finished after its tab closed — handing it to %s", res.get("id"), heir.id)
            note = {"role": "assistant", "content": f"(Painting requested earlier: {intent.what[:160]})"}
            heir.history.append(note)
            await heir._after_paint(res, intent, note)
            return
        if res.get("ok"):
            line = "Done. Here's the new version." if intent.kind == "edit" else "Here it is."
            reply["content"] += f" (Finished: {'edited the picture' if intent.kind == 'edit' else 'painted'} — {res.get('request', intent.what)[:160]}.)"
        elif res.get("cancelled"):
            line = "Stopped."
            reply["content"] += " (Cancelled before it finished.)"
        else:
            line = spoken_failure(res.get("error", ""))
            reply["content"] += " (It failed.)"
            await self.notice(f"Image failed: {res.get('error', 'unknown error')[:300]}", "error")
        self.last_activity = time.time()
        if self.turn is None:
            await self.set_state(self._rest_state())
            await self.start_turn(speak_only=line)
            if res.get("ok") and self.turn is not None:
                # the picture sits inside this reply's bubble, under "Here it is."
                await self.send_json({"type": "image_attach", "id": res["id"], "turn": self.turn.id})
                log.info("image %s attached to reply turn %d", res["id"], self.turn.id)
            if self.turn is not None and self.turn.task is not None:
                await asyncio.wait({self.turn.task}, timeout=30)
        waiting, self.queued = self.queued, []
        for i, text in enumerate(waiting):
            if self.closed or self.turn is not None or self.painting():
                log.info("dropped %d queued utterance(s): something newer took over", len(waiting) - i)
                break
            log.info("answering what was said while painting: %r", text[:80])
            await self.start_turn(text=text)
            if self.turn is not None and self.turn.task is not None:
                await asyncio.wait({self.turn.task}, timeout=config.TURN_WATCHDOG_S + 5)
