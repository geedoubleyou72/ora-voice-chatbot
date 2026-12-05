"""Claude hand-offs inside a turn (A7 / A7.1).

Mixin of ora.session.Session — methods moved verbatim (A4 O4); they log as ora.session."""
from __future__ import annotations

import logging
import re
from typing import Optional
from .. import config, escalate, memory, talkrules
from ..claude import ClaudeError, Search, SPOKEN as CLAUDE_SPOKEN
from ..llm import ClauseChunker, clean_for_speech
from .base import Turn

log = logging.getLogger("ora.session")


async def _spoken(call):
    """A14: Claude's answer through the talk rules (address words, closing question); its own
    A7 length cap stays. Search markers pass through untouched."""
    if not getattr(config, "TALK_RULES", True):
        async for piece in call:
            yield piece
        return

    async def typed():
        async for piece in call:
            yield ("search", piece) if isinstance(piece, Search) else ("text", piece)

    async for ev in talkrules.apply(typed(), cap=0):
        yield ev[1]


class ClaudeTurnsMixin:
    async def _claude_turn(self, turn: Turn, question: Optional[str], *, why: str, route=None,
                           image: Optional[dict] = None, extra_system: str = "", local=None, filler: Optional[str] = None) -> None:
        """Filler → Claude's answer as clauses 1…n of the same turn → local fallback on failure.
        A12: `image` (Anthropic block) rides on the question; `local(turn, kind, reason, filler)`
        replaces the text-only fallback (a vision turn falls back to the 9B *with* the picture);
        `filler` overrides the rotating filler ("" = none, the turn already spoke one)."""
        t_start = turn.ms()
        if turn.ttft_ms is None:
            turn.ttft_ms = t_start
        from ..claude import image_tokens
        from ..spend import CHARS_PER_TOKEN
        extra_chars = int(image_tokens(image) * CHARS_PER_TOKEN) if image else 0
        blocked = escalate.gate(len(question or turn.user_text or "") + extra_chars)
        if blocked:
            if route is not None:
                question = await escalate.collect_question(route, turn.user_text)
            log.info("turn %d escalate (%s) blocked: %s — answering locally", turn.id, why, blocked)
            if local is not None:
                await local(turn, blocked, CLAUDE_SPOKEN.get(blocked, ""), "")
                return
            await self._claude_fallback(turn, blocked, question or turn.user_text, reason=CLAUDE_SPOKEN.get(blocked, ""))
            return

        if filler is None:
            filler = escalate.next_filler()
        cached = bool(self.e.tts.cached_line(filler)) if filler and hasattr(self.e.tts, "cached_line") else True
        if filler:
            await self._say_line(turn, filler)
        await self.send_json({"type": "audio_hold", "turn": turn.id})   # the wait for Claude isn't an audio glitch
        if not cached and hasattr(self.e.tts, "prerender"):
            self.e.tts.prerender(escalate.FILLERS + (escalate.SEARCH_LINE,))   # next time it's instant
        if route is not None:
            try:
                question = await escalate.collect_question(route, turn.user_text)
            except Exception as exc:
                log.warning("turn %d: reading the hand-off question failed (%s) — using what was said", turn.id, exc)
                question = turn.user_text
        question = (question or turn.user_text).strip()
        if turn.cancelled:
            return
        msgs = escalate.build_context(self.history, question, exclude={id(m) for m in self._seed_rows}, image=image)
        log.info("turn %d escalate → claude (%s): q %d chars, %d context rows, filler %s at %.0f ms",
                 turn.id, why, len(question), len(msgs) - 1, "cached" if cached else "live", t_start)
        await self.send_json({"type": "claude", "turn": turn.id, "state": "asking", "model": config.A7_MODEL, "why": why})

        system = escalate.claude_system() + (("\n\n" + extra_system) if extra_system else "")
        call = self.e.claude.call(msgs, system=system, purpose="vision" if image else "escalate",
                                  tools=escalate.claude_tools())
        searched = False
        chunker = ClauseChunker()
        allow_tags = self.e.tts.engine == "turbo"
        got = ""
        clipped = False
        cap = int(getattr(config, "A7_SPOKEN_MAX_CHARS", 0) or 0)
        err: Optional[ClaudeError] = None
        try:
            async for piece in _spoken(call):
                if turn.cancelled:
                    break
                if isinstance(piece, Search):
                    if not searched:
                        searched = True
                        await self.send_json({"type": "claude", "turn": turn.id, "state": "searching"})
                        await self._say_line(turn, escalate.SEARCH_LINE)
                        await self.send_json({"type": "audio_hold", "turn": turn.id})
                    continue
                if cap and len(got) >= cap and re.search(r"[.!?][\"')\]]?\s*$", got):
                    clipped = True                 # spoken-length safety net: stop at a sentence end
                    break
                got += piece
                await self.send_json({"type": "token", "turn": turn.id, "text": piece})
                for clause in chunker.feed(piece):
                    await self._emit_clause(turn, clause, allow_tags)
            if not turn.cancelled:
                tail = chunker.flush()
                if tail:
                    await self._emit_clause(turn, tail, allow_tags)
        except ClaudeError as e:
            err = e
        finally:
            await call.aclose()
        r = call.result
        turn.claude = {"model": r.model, "why": why, "ok": r.ok or clipped, "usd": round(r.usd, 5), "ms": r.ms,
                       "ttft_ms": r.ttft_ms, "error": err.kind if err else None,
                       "in": r.usage.input_tokens if r.usage else 0, "out": r.usage.output_tokens if r.usage else 0,
                       "searches": r.usage.web_search_requests if r.usage else 0, "clipped": clipped}
        if clipped:
            log.info("turn %d: Claude's answer stopped at %d chars (A7_SPOKEN_MAX_CHARS %d)", turn.id, len(got), cap)
        if r.search_off:
            await self.notice("Web search is turned off for your Anthropic organization (console › Settings › "
                              "Capabilities), so Claude answered without it.", "warn")
        summ = self.e.claude.ledger.summary()
        await self.send_json({"type": "claude", "turn": turn.id, "state": "done" if (r.ok or clipped) else "failed", **turn.claude,
                              "month_usd": summ["usd"], "cap": summ["cap"]})
        if turn.cancelled:
            return
        if err is not None and not got.strip():
            if local is not None:
                await local(turn, err.kind, err.spoken, filler)
                return
            await self._claude_fallback(turn, err.kind, question, reason=err.spoken, filler=filler)
            return
        if err is not None:
            await self._say_line(turn, escalate.LOST_LINE)
        answer = clean_for_speech(got, allow_tags=False)
        turn.reply = (filler + (" " + escalate.SEARCH_LINE if searched else "") + " " + answer
                      + (" " + escalate.LOST_LINE if err else "")).strip()
        self.history.append({"role": "assistant", "content": answer or got})
        self._claude_last = True
        turn.llm_done = True
        if turn.clauses == 0:
            await self._speak(turn, "I didn't come up with anything to say.")
        else:
            turn.maybe_complete()
        await self._finish(turn, log_memory=True)

    async def _claude_fallback(self, turn: Turn, kind: str, question: str, *, reason: str, filler: str = "") -> None:
        """Claude unavailable → one spoken line, then the local 8B answers the same turn."""
        if kind != "disabled":
            await self.notice(f"Claude: {reason or kind} The local model answered instead.", "warn")
        line = f"{reason} {escalate.FALLBACK_TAIL}".strip() if kind != "disabled" else ""
        if line:
            await self._say_line(turn, line)
        prefix = " ".join(x for x in (filler, line) if x)
        system = memory.compose_system_prompt() + "\n\nAnswer this one yourself, as well as you can."
        messages = [{"role": "system", "content": system}] + self.history
        try:
            events = self._llm_events(messages, tools=None)
        except Exception as exc:
            await self._llm_failed(turn, exc)
            return
        await self._local_reply(turn, "", events, prefix=prefix)
