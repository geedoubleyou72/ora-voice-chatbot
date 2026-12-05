"""A16: the live brain's clock note (C1) and corrections that fix memory (C2).

Mixin of ora.session.Session."""
from __future__ import annotations

import asyncio
import logging
import time

from .. import clock, config, corrections, episodes, memory, profile

log = logging.getLogger("ora.session")


class FactsMixin:
    def _clock_note(self) -> str:
        """Date/time + day counts for this message only ('' if anything goes wrong)."""
        try:
            return clock.note(memory.profile_texts())
        except Exception:
            log.exception("clock note failed — answering without it")
            return ""

    def _maybe_correction(self, turn, text: str) -> None:
        """Grant's line reads as a correction of ORA's last reply → check memory once ORA is quiet."""
        if not getattr(config, "CORRECTIONS_FIX_MEMORY", True) or not corrections.is_correction(text):
            return
        said = next((m.get("content", "") for m in reversed(self.history) if m.get("role") == "assistant"), "")
        if not isinstance(said, str) or not said.strip():
            return
        self._fire(self._correction(turn.id, said, text))

    async def _correction(self, turn_id: int, said: str, text: str) -> None:
        try:
            path = memory._paths()["profile"]
            prof = await asyncio.get_running_loop().run_in_executor(None, profile.load, path)
            cands = corrections.shortlist(said, [(s, l.text) for s, l in prof.all()])
            if not cands:
                log.info("turn %d correction: no memory line matches what ORA said — nothing to fix", turn_id)
                return
            end = time.time() + 60                       # after ORA has finished: don't slow the reply itself
            await asyncio.sleep(0.2)
            while time.time() < end and not self.closed and (self.ora_speaking()
                                                             or (self.turn is not None and self.turn.id == turn_id)):
                await asyncio.sleep(0.25)
            if self.closed:
                return
            t0 = time.perf_counter()
            meta: dict = {}
            msgs = corrections.messages(said, text, cands)
            limit = float(getattr(config, "CORRECTION_TIMEOUT_S", 25))
            try:
                raw = await episodes.ask(self.e.llm, msgs, 220, 0.0, limit,
                                         response_format=corrections.schema(len(cands)), meta=meta)
            except asyncio.TimeoutError:
                raise
            except Exception as exc:                     # LM Studio refused the schema → plain JSON
                log.info("turn %d correction: structured output refused (%s) — plain JSON", turn_id, str(exc)[:80])
                raw = await episodes.ask(self.e.llm, msgs, 220, 0.0, limit)
            res = corrections.parse(raw, cands, text)
            done = await asyncio.get_running_loop().run_in_executor(None, corrections.apply, path, res)
            ms = (time.perf_counter() - t0) * 1000.0
            log.info("turn %d correction (%d candidate line(s), %.0f ms): removed %s · added %s", turn_id, len(cands), ms,
                     [t for _, t in done["removed"]] or "nothing", done["added"][1] if done["added"] else "nothing")
            for sec, line in done["removed"]:
                memory._profile_log(sec, line, "correction", "remove")
                await self.notice(f"Memory fixed — removed ({sec}): {line[:140]}")
            if done["added"]:
                memory._profile_log(done["added"][0], done["added"][1], "you said", "add")
                await self.notice(f"Memory: added ({done['added'][0]}): {done['added'][1][:140]}")
            if done["removed"] or done["added"]:
                await self.send_json({"type": "mem", "op": "changed", "why": "correction"})
        except Exception as exc:
            log.warning("turn %d correction check failed: %s", turn_id, str(exc)[:160] or type(exc).__name__)
