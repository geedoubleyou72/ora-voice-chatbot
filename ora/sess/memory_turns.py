"""Voice memory intents (forget / that's wrong) and per-turn recall (A10.3, A10.4).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Optional
from .. import config, memory, memtab, memtext, recall
from .base import Turn, _RECALL_POOL

log = logging.getLogger("ora.session")


class MemoryTurnsMixin:
    # ------------------------------------------------------------ forgetting (A10.4)
    async def _memory_intent(self, turn: Turn, text: str, used: Optional[dict], pend: Optional[dict]) -> bool:
        """Voice forgetting. True = this turn was handled here (never reaches the LLM)."""
        if pend is not None:
            if pend["kind"] == "about":
                ans = memtab.yes_no(text)
                if ans == "yes":
                    res = await self.e.stt.run(memtab.forget_about, pend["about"])
                    if res.get("ok"):
                        self._drop_history(lambda m: memtab.mentions(m, pend["words"]))
                        await self.notice(f"Forgot everything about {pend['about']}: {res['turns']} exchange(s), "
                                          f"{res['episodes']} summary(ies) to rebuild, {len(res['profile'])} profile line(s).")
                        await self.send_json({"type": "mem", "op": "changed", "why": "forget_about"})
                    await self._speak(turn, memtab.done_line(res))
                    await self._finish(turn, log_memory=False)
                    return True
                if ans == "no":
                    log.info("turn %d forget about %r: Grant said no — kept", turn.id, pend["about"])
                    await self._speak(turn, "Okay, I'll keep it.")
                    await self._finish(turn, log_memory=False)
                    return True
                log.info("turn %d forget about %r: not confirmed (%r) — kept, answering normally", turn.id, pend["about"], text[:60])
            elif pend["kind"] == "wrong":
                which = memtab.pick(text, len(pend["lines"]))
                if which is not None:
                    gone = []
                    for i in which:
                        got = await self.e.stt.run(memtab.remove_profile_text, pend["lines"][i])
                        if got:
                            gone.append(got["text"])
                    if gone:
                        await self.send_json({"type": "mem", "op": "changed", "why": "wrong"})
                        await self.notice("Removed from your profile: " + " · ".join(g[:100] for g in gone))
                    await self._speak(turn, "Okay, I've dropped that." if gone else "Okay, I'll leave them.")
                    await self._finish(turn, log_memory=False)
                    return True
                log.info("turn %d that's-wrong pick unclear (%r) — kept, answering normally", turn.id, text[:60])

        intent = memtab.parse_forget(text)
        if intent is not None and intent[0] == "that":
            res = await self.e.stt.run(memtab.forget_last, memory.current_session())
            if not res.get("ok"):
                log.warning("turn %d forget that failed: %s", turn.id, res.get("error"))
                await self._speak(turn, f"I couldn't forget that — {res.get('error') or 'something went wrong'}.")
            elif res.get("nothing"):
                await self._speak(turn, "There's nothing from this conversation to forget yet.")
            else:
                u, a = res.get("user", ""), res.get("assistant", "")
                self._drop_history(lambda m: m in (u, a), last_pair=True)
                await self.send_json({"type": "forgot", "user": u, "assistant": a})
                await self.send_json({"type": "mem", "op": "changed", "why": "forget_that"})
                extra = f" I've also taken “{res['profile'][0]}” out of your profile." if res.get("profile") else ""
                await self.notice(f"Forgotten: “{u[:90]}”" + (f" — and {len(res['profile'])} profile line(s)" if res.get("profile") else ""))
                await self._speak(turn, "Forgotten." + extra)
            await self._finish(turn, log_memory=False)
            return True

        if intent is not None and intent[0] == "about":
            about = intent[1]
            log.info("turn %d forget request about %r", turn.id, about)
            pv = await self.e.stt.run(memtab.preview_about, about)
            if not pv.get("ok"):
                await self._speak(turn, pv.get("error") or "I couldn't search my memory just now.")
            else:
                if pv.get("total"):
                    self._mem_pending = {"kind": "about", "about": pv["about"], "words": pv["words"]}
                await self.send_json({"type": "mem", "op": "forget_preview", **{k: v for k, v in pv.items()
                                                                                    if k not in ("turn_ids", "episode_ids")}})
                await self._speak(turn, memtab.preview_line(pv))
            await self._finish(turn, log_memory=False)
            return True

        if memtab.THATS_WRONG.match(text or "") and used and used.get("lines"):
            lines = list(dict.fromkeys(used["lines"]))[:2]
            if len(lines) == 1:
                got = await self.e.stt.run(memtab.remove_profile_text, lines[0])
                if got:
                    await self.send_json({"type": "mem", "op": "changed", "why": "wrong"})
                    await self.notice(f"Removed from your profile ({got['section']}): {got['text'][:140]}")
                    await self._speak(turn, f"Got it. I've dropped “{memtext._echo('fact', got['text'])}” from what I know about you.")
                else:
                    await self._speak(turn, "Got it — that line's already gone from your profile.")
            else:
                self._mem_pending = {"kind": "wrong", "lines": lines}
                await self._speak(turn, f"Which one's wrong — “{memtext._echo('fact', lines[0])}”, "
                                        f"or “{memtext._echo('fact', lines[1])}”?")
            await self._finish(turn, log_memory=False)
            return True
        return False

    def _drop_history(self, gone, *, last_pair: bool = False) -> None:
        """Take forgotten words out of what the model sees this conversation.
        last_pair: only the newest user/assistant pair that matches."""
        if last_pair:
            for i in range(len(self.history) - 1, -1, -1):
                if gone(self.history[i].get("content", "")):
                    role = self.history[i].get("role")
                    lo = i - 1 if role == "assistant" and i > 0 and self.history[i - 1].get("role") == "user" else i
                    hi = i + 1 if role == "user" and i + 1 < len(self.history) and self.history[i + 1].get("role") == "assistant" else i
                    del self.history[lo:hi + 1]
                    break
        else:
            keep, skip = [], False
            for i, m in enumerate(self.history):
                if m.get("role") == "user":
                    nxt = self.history[i + 1].get("content", "") if i + 1 < len(self.history) else ""
                    skip = gone(m.get("content", "")) or gone(nxt)
                if not skip:
                    keep.append(m)
            self.history = keep
        if self.history and self.history[0].get("role") != "user":
            self.history = self.history[1:]

    # ------------------------------------------------------------ local reply
    async def _recall_note(self, turn: Turn, text: str) -> str:
        """A10.3: search memory for this message under a hard timeout. Returns
        the block to prepend to the outgoing user message ('' = none)."""
        if not (config.RECALL_ENABLED and config.MEMORY_ENABLED):
            return ""
        t0 = time.perf_counter()
        excl = [m.get("content", "") for m in self.history if m.get("role") == "user"]
        fut = self.loop.run_in_executor(_RECALL_POOL, functools.partial(
            memory.recall_for_turn, text, exclude_texts=excl,
            state={"last_turn": self._recall_state["last_turn"], "topics": set(self._recall_state["topics"])},
            turn_no=self.turn_no))
        limit = max(5, int(config.RECALL_TIMEOUT_MS)) / 1000.0
        try:
            res = await asyncio.wait_for(fut, timeout=limit)
        except asyncio.TimeoutError:
            turn.recall_ms = (time.perf_counter() - t0) * 1000
            log.info("turn %d recall: timed out at %.0f ms — answering without it", turn.id, turn.recall_ms)
            return ""
        except Exception:
            log.exception("turn %d recall failed — answering without it", turn.id)
            return ""
        turn.recall_ms = (time.perf_counter() - t0) * 1000
        turn.recall_hits = len(res.hits)
        used = [h.line for h in res.hits if h.kind == "profile" and h.line]
        self._mem_used = {"turn": turn.id, "lines": used, "saved": False} if used else None
        log.info("turn %d %s (wall %.0f ms)", turn.id, res.summary(), turn.recall_ms)
        if res.callback is not None:
            recall.commit_callback(self._recall_state, res.callback, self.turn_no)
        if res.hits:
            await self.send_json({"type": "recall", "turn": turn.id, "hits": len(res.hits),
                                  "ms": round(turn.recall_ms), "callback": res.callback is not None})
        return res.block
