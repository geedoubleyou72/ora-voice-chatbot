"""The first-run personal interview inside the voice loop (A10.2b).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from .. import memory
from .base import Turn, _CANCEL

log = logging.getLogger("ora.session")


class InterviewMixin:
    def _iv(self):
        """A10.2b first-run interview (engine-wide; None if the bank/archive is unusable)."""
        iv = getattr(self.e, "interview", None)
        return iv if iv is not None and iv.bank is not None else None

    def interview_due(self) -> bool:
        iv = self._iv()
        try:
            return bool(iv and not iv.active and iv.due())
        except Exception:
            log.exception("interview: due check failed")
            return False

    # ------------------------------------------------------------ interview (A10.2b)
    async def _interview_open(self, turn: Turn, *, asked: bool) -> None:
        """Start or resume the interview inside `turn` (speaks the opening)."""
        iv = self._iv()
        if iv is None or not iv.available():
            await self._speak(turn, "The interview isn't available right now — my memory store didn't open.")
            await self._finish(turn, log_memory=False)
            return
        if self.working():
            await self.notice("Switch back to voice mode first — the interview is spoken.")
            return
        plan = iv.start()
        log.info("turn %d interview %s (%s)%s", turn.id, plan.kind, "asked" if asked else "first launch",
                 f" → {plan.next_qid}" if plan.next_qid else "")
        if not plan.done:
            iv.commit(plan)
        await self._speak(turn, plan.say)
        await self._finish(turn, log_memory=False)

    async def _interview_turn(self, turn: Turn, text: str) -> None:
        iv = self._iv()
        if _CANCEL.match(text or ""):
            log.info("turn %d interview: %r — stop word, question stays open", turn.id, text[:40])
            return
        asked = iv.follow or (iv.bank.by_id[iv.cur].text if iv.cur in iv.bank.by_id else "")
        plan = await iv.answer(text)
        if plan is None or turn.cancelled:
            return                      # stored but not committed: more words from Grant extend this answer
        iv.commit(plan)
        log.info("turn %d interview %s → %s", turn.id, plan.kind,
                 plan.follow and f"follow-up on {plan.next_qid}" or plan.next_qid or ("paused" if plan.pause else "complete"))
        if plan.answered:
            self.loop.run_in_executor(None, functools.partial(memory.log_turn, text, plan.say, "interview", question=asked))
        await self._speak(turn, plan.say)
        await self._finish(turn, log_memory=False)

    async def start_interview(self, *, auto: bool = False) -> None:
        """First launch (greet) or the Memory tab's Start/Resume."""
        iv = self._iv()
        if iv is not None and iv.active:
            await self.notice("The interview is already running.")
            return
        if self.sleeping:
            self.sleeping = False
        self.last_activity = time.time()
        async with self._tlock():                # O4 #7
            if self.turn is not None:
                await self.abort_turn("interview")
            turn = Turn("system", "")
            self.turn = turn
            self.turn_no += 1
            turn.task = self.loop.create_task(self._run_interview_open(turn, auto), name=f"ora-turn-{turn.id}")

    async def _run_interview_open(self, turn: Turn, auto: bool) -> None:
        try:
            await self.set_state("thinking", turn=turn.id)
            await self._interview_open(turn, asked=not auto)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.exception("interview: could not start")
            await self.notice(f"Interview failed to start: {exc}", "error")
            await self.abort_turn("error", turn)
        finally:
            if self.turn is turn:
                self.turn = None
                await self.set_state(self._rest_state())

    def pause_interview(self, *, for_good: bool = False) -> bool:
        iv = self._iv()
        if iv is None:
            return False
        iv.stop(for_good=for_good)
        return True
