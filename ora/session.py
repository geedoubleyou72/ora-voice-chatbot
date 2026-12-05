"""
One Session per WebSocket client: the turn state machine.

    idle ──mic on──► listening ──utterance──► thinking ──first clause──► speaking
      ▲                 ▲                        │                          │
      └────mic off──────┴────────reply done──────┴──────────────────────────┘
                        ▲
                     sleeping (hibernate) — only the wake phrase leaves it

Barge-in: the VAD thread reports speech onset; if a turn is running and
BARGE_IN is on, the turn is aborted (LLM stream cancelled, worker told to drop
the turn, client told to fade+flush) and the new utterance becomes the next
turn. Turn ids are process-global, so stale audio from an aborted turn can be
recognised and dropped at every stage.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import time
from typing import Optional

import numpy as np

from . import audio as A
from . import config, episodes, escalate, imagegen, interview as interview_mod, log as logmod, memory, memtab, memtext, recall, settings, talkrules, workmode
from .llm import BrainDown, ClauseChunker, clean_for_speech
from .vad import VadWorker
from .sess.base import Turn, _CANCEL, _Deflected, _RECALL_POOL
from .sess.voice_gate import VoiceGateMixin
from .sess.interview_flow import InterviewMixin
from .sess.memory_turns import MemoryTurnsMixin
from .sess.work import WorkMixin
from .sess.claude_turns import ClaudeTurnsMixin
from .sess.facts import FactsMixin
from .sess.paint import PaintMixin
from .sess.vision_turns import VisionMixin

log = logging.getLogger("ora.session")


async def _prepend(first: str, events):
    """A14: the routing peek's first text + the rest of the stream, as one typed stream."""
    try:
        if first:
            yield ("text", first)
        if events is not None:
            async for ev in events:
                yield ev
    finally:
        if events is not None and hasattr(events, "aclose"):
            try:
                await events.aclose()
            except Exception:
                pass


class Session(VoiceGateMixin, InterviewMixin, MemoryTurnsMixin, WorkMixin, ClaudeTurnsMixin, PaintMixin, VisionMixin, FactsMixin):
    def __init__(self, ws, engines, client_id: str):
        self.ws = ws
        self.e = engines               # app.Engines: vad, stt, llm, tts, health, claude
        self.id = client_id
        self.loop = asyncio.get_running_loop()
        self.state = "idle"
        self.mic_on = False
        self.sleeping = False
        self._recall_state: dict = {"last_turn": -10 ** 6, "topics": set()}   # A10.3 proactive callbacks
        self._greet_followup = ""                                             # A10.3 open thread after the greeting
        self._mem_used: Optional[dict] = None     # A10.4: profile lines the last turn used or saved ("that's wrong")
        self._mem_pending: Optional[dict] = None  # A10.4: a question ORA asked about forgetting, answered next turn
        self.history: list[dict] = memory.seed_history()
        self._seed_rows = list(self.history)      # A7: earlier sessions' turns never go to Claude (kept alive so ids stay unique)
        self._claude_last = False                 # the previous answered turn came from Claude ("tell me more" goes back)
        self.turn: Optional[Turn] = None
        self.turn_no = 0
        self._turn_lock = asyncio.Lock()          # O4 #7: one turn swap at a time
        self.last_activity = time.time()
        self.closed = False
        self.vad = VadWorker(self.loop, engines.vad, self._on_speech_start,
                             self._on_utterance, self._on_level, speaking=self.ora_speaking)
        self.vad.enabled = False
        self.vad.start()
        self._sleep_task = self.loop.create_task(self._sleep_watch(), name="ora-sleepwatch")
        self._level_last_sent = 0.0
        self._level_last_v = -1.0
        self.speaking_until = 0.0          # wall-clock estimate of when the browser finishes playing
        self._greet_until = 0.0            # same, for the greeting only
        self._verified_at = 0.0            # last time the voiceprint said "that's Grant"
        self._play_t0 = 0.0
        self.enroll: Optional[dict] = None # voiceprint enrollment in progress
        self._barge_pending = False
        self._last_turn_id = 0
        self.queued: list[str] = []          # said while ORA was painting; answered after (A8)
        self.work_history: list[dict] = []   # A11: work mode's own conversation (voice history untouched)

    # ------------------------------------------------------------ transport
    async def send_json(self, obj: dict) -> None:
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception:
            self.closed = True

    async def send_bytes(self, data: bytes) -> None:
        if self.closed:
            return
        try:
            await self.ws.send_bytes(data)
        except Exception:
            self.closed = True

    def _fire(self, coro) -> None:
        self.loop.create_task(coro)

    async def set_state(self, state: str, **extra) -> None:
        if state == "thinking":
            episodes.yield_now("turn")          # A10.2: typed turns too
        if state != self.state:
            self.state = state
            await self.send_json({"type": "state", "state": state, **extra})

    async def notice(self, text: str, level: str = "info") -> None:
        await self.send_json({"type": "notice", "level": level, "text": text})

    # ------------------------------------------------------------ hello
    async def hello(self) -> None:
        await self.send_json({
            "type": "hello",
            "version": config.VERSION,
            "sample_rate": self.e.tts.sr,
            "mic_rate": config.SAMPLE_RATE,
            "settings": settings.schema_payload(),
            "voices": settings.list_voices(),
            "health": self.e.health.payload(),
            "memory": memory.counts(),
            "state": self.state,
            "history": self.history[-6:],
            "speaker": self._spk().status() if self._spk() else None,
            "image": self._studio().payload() if self._studio() else None,
            "build": getattr(self.e, "ui_build", None),
            "appearance": settings.appearance(),
            "work": self._work().status() if self._work() else None,
            "interview": self._iv().status() if self._iv() else {"available": False, "state": "off"},
        })
        self._ui_seen = False
        self._fire(self._stale_ui_check())

    async def _stale_ui_check(self) -> None:
        """A tab left open across an update keeps its old JavaScript (it ignores
        new message types, e.g. inline images). New tabs answer hello with 'ui'."""
        await asyncio.sleep(8)
        if not self.closed and not getattr(self, "_ui_seen", True):
            log.warning("client %s runs an old interface (no 'ui' report) — asked to press F5", self.id)
            await self.notice("This tab is running an older ORA interface. Press F5 to load the new one.", "warn")

    async def ui_report(self, obj: dict) -> None:
        self._ui_seen = True
        log.info("browser: interface build %s (server %s), output device %r, input device %r, context %s Hz, latency base %s ms / output %s ms, keep-alive %s dB",
                 obj.get("build"), getattr(self.e, "ui_build", None), obj.get("sink") or "?", obj.get("mic") or "?", obj.get("rate"),
                 obj.get("base_ms"), obj.get("out_ms"), obj.get("keepalive_db"))

    def _rest_state(self) -> str:
        """Where the state machine settles when no turn is running."""
        if self.sleeping:
            return "sleeping"
        if self.painting():
            return "painting"
        return "listening" if self.mic_on else "idle"

    # ------------------------------------------------------------ mic
    async def set_mic(self, on: bool) -> None:
        self.mic_on = on
        self.vad.enabled = on
        if on:
            self.vad.reset()
            self.last_activity = time.time()
            if self.turn is None:
                await self.set_state(self._rest_state())
        else:
            if self.turn is None:
                await self.set_state(self._rest_state())

    def feed_audio(self, pcm: bytes) -> None:
        if self.mic_on:
            self.vad.feed(pcm)

    # ------------------------------------------------------------ VAD callbacks (on loop)
    def _on_level(self, prob: float, rms: float) -> None:
        # A4 O5: ≤ 12.5/s and only when the VAD value moved (≥ 0.02) or 1 s passed — in silence this was
        # 12.5 messages/s of zeros. The browser only reads vad (rms comes from its own capture worklet).
        now = time.time()
        if now - self._level_last_sent < 0.08:
            return
        v = round(prob, 2)
        if abs(v - getattr(self, "_level_last_v", -1.0)) < 0.02 and now - self._level_last_sent < 1.0:
            return
        self._level_last_sent, self._level_last_v = now, v
        self._fire(self.send_json({"type": "meter", "vad": v}))

    def _on_speech_start(self, frames: int) -> None:
        self.last_activity = time.time()
        episodes.yield_now("speech")            # A10.2: an idle-time episode build hands the brain back at once
        if self.enroll is not None:
            return
        t = self.turn
        if self.working():
            return                  # A11: no voice to talk over; a streaming code answer is never cut by speech
        if self._greeting_active():
            return                  # the greeting is short and its echo sounds like Grant — never self-interrupt
        spk = self._spk()
        if spk and spk.active() and config.BARGE_IN and not self.sleeping and self.ora_speaking():
            # verify it's Grant before stopping ORA — her own echo sounds like him
            if not self._barge_pending:
                self._barge_pending = True
                self._fire(self._verify_barge())
            return
        if t and not t.cancelled and config.BARGE_IN and not self.sleeping:
            if not self.ora_speaking():
                return              # she hasn't made a sound yet — his finished line replaces this turn and joins it
            log.info("barge-in on turn %d after %d speech frames", t.id, frames)
            self._fire(self.abort_turn("barge-in"))

    def _greeting_active(self) -> bool:
        t = self.turn
        return bool((t is not None and t.greeting and not t.cancelled) or time.time() < self._greet_until)

    def _on_utterance(self, audio: np.ndarray) -> None:
        self.last_activity = time.time()
        if self.enroll is not None:
            self._fire(self._enroll_clip(audio))
            return
        if self._greeting_active():
            log.info("utterance ignored: greeting still playing (%.1fs audio)", audio.size / config.SAMPLE_RATE)
            return
        if self.turn is not None and self.working():
            self._fire(self._heard_during_work(audio))
            return
        if self.turn is not None and not config.BARGE_IN:
            log.info("utterance ignored: turn %d still running (barge-in off)", self.turn.id)
            return
        spk = self._spk()
        if spk and spk.active():
            self._fire(self._gate_then_turn(audio))
            return
        if spk and spk.shadow_ready():                      # A13 S0: data while Only me is off
            self._fire(self._shadow_score(audio, self.ora_speaking()))
        self._fire(self.start_turn(audio=audio))

    # ------------------------------------------------------------ turns
    async def start_turn(self, *, audio: Optional[np.ndarray] = None, text: str = "",
                         speak_only: str = "", greeting: bool = False) -> None:
        # O4 #7: abort_turn awaits (cancel message) before self.turn is swapped — two starts
        # racing there each made a turn and one ran on orphaned. The lock makes the swap atomic.
        async with self._tlock():
            if self.turn is not None:
                old = self.turn
                if (audio is not None and not speak_only and old.source == "voice" and old.user_text
                        and old.first_audio_ms is None and not old.cancelled and not old.vision and not old.claude
                        and not old.greeting):
                    # 2026-10-12 19:54: "Hey, what's up?" … "And then…" — he hadn't finished; she hadn't spoken.
                    # Drop her unstarted answer quietly and answer both pieces as one line.
                    self._carry = {"text": old.user_text, "at": time.time(), "turn": old.id}
                await self.abort_turn("superseded")
            source = "voice" if audio is not None else ("system" if speak_only else "text")
            turn = Turn(source, text)
            turn.greeting = greeting
            if not greeting:
                self._greet_until = 0.0
            self.turn = turn
            self.turn_no += 1
            turn.task = self.loop.create_task(self._run_turn(turn, audio, text, speak_only),
                                              name=f"ora-turn-{turn.id}")

    def _tlock(self) -> asyncio.Lock:
        lk = getattr(self, "_turn_lock", None)
        if lk is None:
            lk = self._turn_lock = asyncio.Lock()
        return lk

    async def abort_turn(self, reason: str, turn: Optional[Turn] = None) -> None:
        """Abort the current turn, or (O4 #7) exactly `turn` — a turn's own watchdog/error
        path must never cancel a newer turn that replaced it."""
        t = self.turn if turn is None else turn
        if t is None or t.cancelled:
            return
        t.cancelled = True
        current = self.turn is t
        if current:
            self.speaking_until = 0.0
            self._greet_until = 0.0
        log.info("turn %d aborted (%s) at %.0f ms", t.id, reason, t.ms())
        self.e.tts.cancel(t.id)
        await self.send_json({"type": "cancel", "turn": t.id, "reason": reason})
        if t.task and t.task is not asyncio.current_task():
            t.task.cancel()
        t.pending.clear()
        t.llm_done = True
        t.complete.set()
        if self.turn is t:
            self.turn = None
        if current or self.turn is None:
            await self.set_state(self._rest_state())

    async def _run_turn(self, turn: Turn, audio: Optional[np.ndarray], text: str, speak_only: str) -> None:
        try:
            limit = config.WORK_TURN_WATCHDOG_S if self.working() else config.TURN_WATCHDOG_S
            await asyncio.wait_for(self._turn_body(turn, audio, text, speak_only), timeout=limit)
        except asyncio.CancelledError:
            pass
        except asyncio.TimeoutError:
            log.warning("turn %d watchdog fired after %ss", turn.id, limit)
            await self.notice("That reply took too long — cancelled.", "warn")
            await self.abort_turn("watchdog", turn)
        except Exception as exc:
            log.exception("turn %d failed", turn.id)
            await self.notice(f"Turn failed: {exc}", "error")
            await self.abort_turn("error", turn)
        finally:
            if self.turn is turn:
                self.turn = None
                await self.set_state(self._rest_state())

    async def _turn_body(self, turn: Turn, audio: Optional[np.ndarray], text: str, speak_only: str) -> None:
        await self.set_state("thinking", turn=turn.id)

        # ---- 1. what did the user say
        if audio is not None:
            t0 = time.perf_counter()
            text = await self.e.stt.transcribe(audio)
            turn.stt_ms = (time.perf_counter() - t0) * 1000.0
            log.info("turn %d stt %.0f ms (%.1fs audio): %r", turn.id, turn.stt_ms, audio.size / config.SAMPLE_RATE, text[:120])
            if hasattr(self.e.stt, "shadow"):
                self.e.stt.shadow(audio, text, turn.stt_ms)          # A15 M3: comparison only, off the reply path
            await self.send_json({"type": "stt", "turn": turn.id, "text": text, "ms": round(turn.stt_ms)})
            if not text or len(text.strip(" .,!?")) < 2:
                return
            if not speak_only:                     # A13 S2: "that was me" → answer the line ORA just ignored
                claimed = await self._claim_in_turn(text)
                if claimed is not None:
                    audio = claimed
                    t0 = time.perf_counter()
                    text = await self.e.stt.transcribe(audio)
                    turn.stt_ms += (time.perf_counter() - t0) * 1000.0
                    log.info("turn %d: that was me → answering the ignored line: %r", turn.id, text[:120])
                    await self.send_json({"type": "stt", "turn": turn.id, "text": text, "ms": round(turn.stt_ms), "claimed": True})
                    if not text or len(text.strip(" .,!?")) < 2:
                        return
        carry, self._carry = getattr(self, "_carry", None), None
        if carry and audio is not None and not speak_only and time.time() - carry["at"] < float(config.JOIN_UNANSWERED_S):
            if self.history and self.history[-1].get("role") == "user" and self.history[-1].get("content") == carry["text"]:
                self.history.pop()                 # the unanswered piece rejoins this line instead
            log.info("turn %d: joined with the unanswered line of turn %d: %r + %r", turn.id, carry["turn"],
                     carry["text"][:80], text[:80])
            text = f"{carry['text'].rstrip()} {text.lstrip()}"
        turn.user_text = text
        if not speak_only:                         # A10.4: what the previous turn used / asked lives one turn
            mem_used, self._mem_used = getattr(self, "_mem_used", None), None
            mem_pend, self._mem_pending = getattr(self, "_mem_pending", None), None
        else:
            mem_used = mem_pend = None

        # ---- 2. intercepts that never reach the LLM
        if speak_only:
            extra = ""
            if getattr(turn, "greeting", False):
                extra, self._greet_followup = self._greet_followup, ""   # A10.3: open thread from last time
            cached = self.e.tts.cached_greeting() if getattr(turn, "greeting", False) else None
            if cached is None and hasattr(self.e.tts, "cached_line"):
                cached = self.e.tts.cached_line(speak_only)          # e.g. the barge-in apology
            if cached and extra:
                await self._play_prerendered(turn, speak_only, *cached, more=True)
                await self._speak(turn, extra)
                turn.reply = f"{speak_only} {extra}"
            elif cached:
                await self._play_prerendered(turn, speak_only, *cached)
            else:
                await self._speak(turn, f"{speak_only} {extra}".strip())
            await self._finish(turn, log_memory=False)
            return

        if self.painting():
            await self._while_painting(turn, text)
            return

        # ---- A11 work mode: every line goes to the work model, except the switch back
        cmd = workmode.parse(text)
        w = self._work()
        if w is not None and w.busy:
            await self.notice("Still switching models — one moment.")
            await self._work_busy_line(turn)          # A15.1: spoken too (pre-rendered only, ≤ every 10 s)
            return
        if w is not None and w.active:
            if cmd == "off":
                await self._work_switch(turn, False)
            elif cmd == "on":
                await self.notice(f"Already in work mode ({w.model}).")
            elif _CANCEL.match(text or ""):
                pass                                    # nothing running to stop
            else:
                await self._work_turn(turn, text)
            return
        if cmd == "on" and w is not None:
            await self._work_switch(turn, True)
            return
        if cmd == "off":
            await self._speak(turn, "I'm already in voice mode.")
            await self._finish(turn, log_memory=False)
            return

        if self.sleeping:
            if audio is not None and not self._is_wake(text):
                log.info("turn %d ignored while sleeping: %r", turn.id, text[:60])
                return
            self.sleeping = False
            await self.notice("Awake.")
            if audio is not None:
                await self._speak(turn, config.WAKE_REPLY or "Yes?")
                await self._finish(turn, log_memory=False)
                return

        if audio is not None and self._is_wake(text) and len(text.split()) <= len((config.WAKE_PHRASE or "").split()) + 1:
            await self._speak(turn, config.WAKE_REPLY or "Yes?")
            await self._finish(turn, log_memory=False)
            return

        # ---- A10.2b first-run interview: every line is an answer (or skip / go back / later)
        iv = self._iv()
        if iv is not None and iv.active:
            await self._interview_turn(turn, text)
            return
        if iv is not None and interview_mod.RESUME.search(text or "") and len(text.split()) <= 12:
            await self._interview_open(turn, asked=True)
            return

        # ---- A10.4 forgetting by voice: "forget that" · "forget everything about X" · "that's wrong"
        if await self._memory_intent(turn, text, mem_used, mem_pend):
            return
        self._maybe_correction(turn, text)                # A16: "No, I was born in 1980" → fix the memory line behind it

        # ---- A12 vision: "what do you see" · "look at my screen" · "look again" · yes/no to "send it to Claude?"
        if await self._vision_intent(turn, text):
            return

        fact = memtext.extract(text)
        if fact:
            try:
                kind, stored = await self.e.stt.run(memory.remember, fact)
            except Exception as exc:                 # O4 #12: a locked profile.md must not crash the turn
                log.warning("turn %d: remember failed: %s", turn.id, exc)
                await self.notice(f"Couldn't save that to memory ({str(exc)[:120] or type(exc).__name__}).", "warn")
                await self._speak(turn, "Sorry, I couldn't save that just now. Try again in a moment.")
                await self._finish(turn, log_memory=False)
                return
            await self.send_json({"type": "memory", **memory.counts(), "saved": kind, "text": stored})
            await self.notice(f"Saved to memory ({'personality' if kind == 'personality' else 'facts'}): {stored[:140]}")
            self._mem_used = {"turn": turn.id, "lines": [stored], "saved": True}
            await self._speak(turn, memtext.confirmation_line(kind, stored))
            await self._finish(turn, log_memory=True)
            return

        if memtext.is_recall(text):
            line = await self.e.stt.run(memory.recall_line)
            log.info("turn %d memory read-back from disk (%d chars)", turn.id, len(line))
            await self._speak(turn, line)
            await self._finish(turn, log_memory=True)
            return

        studio = self._studio()
        if studio is not None and config.IMAGE_ENABLED:
            intent = imagegen.parse(text, have_image=studio.have_recent())
            if intent is not None:
                await self._paint_turn(turn, intent)
                return

        # ---- 2b. "Think hard …" → Claude, no local round trip (A7)
        was_claude, self._claude_last = getattr(self, "_claude_last", False), False
        forced = escalate.parse_think(text) if config.A7_ENABLED else None
        if forced is not None:
            question = forced or self._last_user_question() or text
            self._push_user(text)
            await self._claude_turn(turn, question, why="think-hard")
            return
        offer = escalate.offer_tool()
        if offer and was_claude and escalate.is_more(text):
            log.info("turn %d route: follow-up to Claude's last answer → Claude", turn.id)
            self._push_user(text)
            await self._claude_turn(turn, "Tell me more about that — the next most useful details.", why="follow-up")
            return
        memq = bool(config.RECALL_ENABLED) and recall.is_memory_question(text)
        if memq and offer:
            log.info("turn %d route: memory question → answered locally from memory (no hand-off)", turn.id)
            offer = False
        if offer and config.A7_LIVE_ROUTER and escalate.search_enabled() and escalate.needs_live(text):
            log.info("turn %d route: live question → Claude with web search", turn.id)
            self._push_user(text)
            await self._claude_turn(turn, text, why="live")
            return

        # ---- 3. the LLM, clause by clause
        self._push_user(text)
        system = memory.compose_system_prompt()
        if offer and config.A7_USE_TOOL and config.A7_TOOL_HINT:
            system = system + "\n\n" + escalate.TOOL_HINT
        if offer and config.A7_TAG_HINT:
            system = system + "\n\n" + escalate.TAG_HINT
        if memtab.FORGET_WORD.search(text or ""):          # A10.5: the 8B once said "Consider it deleted."
            system = system + "\n\n" + memtab.NO_FAKE_FORGET
            log.info("turn %d: forget-ish wording not matched as a command — model told it can't delete", turn.id)
        hist = self.history
        note = await self._recall_note(turn, text)        # A10.3: rides on this message only, never stored
        if turn.cancelled:
            return
        tail = self._clock_note()                           # A16: date/time + day counts — at the END of this message
        if (note or tail) and hist and hist[-1].get("role") == "user":   # only, so the cached prefix runs up to his words
            hist = hist[:-1] + [{"role": "user", "content": (note or "") + hist[-1]["content"] + (f"\n\n{tail.strip()}" if tail else "")}]
        messages = [{"role": "system", "content": system}] + hist
        try:
            events = self._llm_events(messages, tools=[escalate.TOOL] if offer and config.A7_USE_TOOL else None)
            r = await escalate.route(events)
        except Exception as exc:
            await self._llm_failed(turn, exc)
            return
        if turn.cancelled:
            return
        turn.ttft_ms = turn.ms()
        log.info("turn %d route: %s (tool %s)", turn.id, f"local model handed off via {r.via}" if r.kind == "escalate" else "local",
                 "offered" if offer and config.A7_USE_TOOL else "not offered")
        if r.kind == "escalate":
            await self._claude_turn(turn, None, why=f"8b-{r.via}", route=r)
            return
        rescue = bool(offer and config.A7_DEFLECT_RESCUE)
        try:
            await self._local_reply(turn, r.first, r.events, rescue=rescue)
        except _Deflected as d:
            log.info("turn %d route: 8B deflected (%r) → Claude instead", turn.id, d.clause[:80])
            await self._claude_turn(turn, text, why="8b-deflect")

    def _push_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})
        # Trim in blocks, not one exchange per turn: a window that slides every
        # turn changes the prompt right after the system message, so LM Studio's
        # prompt cache misses and re-reads the whole history (ttft 350-450 ms vs
        # 100-130 ms, log 2026-09-23). Dropping the oldest half at once keeps the
        # prefix byte-identical for the next several turns.
        keep = max(1, config.HISTORY_TURNS) * 2
        if len(self.history) > keep:
            self.history = self.history[-max(2, keep // 2):]
            if self.history and self.history[0]["role"] != "user":
                self.history = self.history[1:]

    def _llm_events(self, messages: list[dict], *, tools=None):
        """Typed brain stream (Ollama / LM Studio); plain text-only clients (older fakes) are adapted."""
        if hasattr(self.e.llm, "stream_events"):
            return self.e.llm.stream_events(messages, tools=tools)

        async def adapt():
            async for d in self.e.llm.stream_chat(messages):
                yield ("text", d)
        return adapt()

    def _last_user_question(self) -> str:
        """For a bare "think hard about that": the user's previous question (this session)."""
        seed = {id(m) for m in self._seed_rows}
        for m in reversed(self.history):
            if m.get("role") != "user" or id(m) in seed:
                continue
            q = escalate.parse_think(m.get("content", ""))
            if q is None:
                return m.get("content", "")
            if q:                                    # an earlier "think hard about X" → X
                return q
        return ""

    async def _llm_failed(self, turn: Turn, exc: Exception) -> None:
        if self.history and self.history[-1].get("role") == "user":
            self.history.pop()
        if turn.cancelled:
            return
        log.warning("turn %d LLM error: %s", turn.id, str(exc) or type(exc).__name__)   # O6: ReadTimeout has no text
        name = self.e.llm.name() if hasattr(self.e.llm, "name") else "LM Studio"
        if isinstance(exc, BrainDown):
            # A18: the server isn't there at all — say so at once (pre-rendered), it's being restarted
            await self.notice(f"{name} isn't running ({exc}). ORA is trying to start it — "
                              "if this keeps up, check Tune › Advanced › Ollama program path.", "error")
            line = (getattr(config, "BRAIN_DOWN_LINE", "") or "").strip() or "My brain isn't running."
            cached = self.e.tts.cached_line(line) if hasattr(self.e.tts, "cached_line") else None
            if cached and not turn.pending and turn.clauses == 0:
                await self._play_prerendered(turn, line, *cached)
            else:
                await self._speak(turn, line)
            await self._finish(turn, log_memory=False)
            return
        if name == "LM Studio":
            await self.notice("LM Studio isn't answering. Is the server running with a model loaded?", "error")
        else:
            await self.notice(f"{name} didn't answer: {(str(exc) or type(exc).__name__)[:160]}", "error")
        await self._speak(turn, "I can't reach my language model right now.")
        await self._finish(turn, log_memory=False)

    async def _stream_clauses(self, turn: Turn, first: str, events, *, strip_tag: bool = False,
                              rescue: bool = False) -> str:
        """Feed local text (first chunk already read + the rest of the stream) through
        the chunker → TTS. Returns the raw text. Raises on stream errors.
        rescue: the first clause is checked before it is spoken or shown; an "I can't
        access current information" opener raises _Deflected (A7 hand-off instead)."""
        chunker = ClauseChunker()
        allow_tags = self.e.tts.engine == "turbo"
        raw = ""
        held: list[str] = []                       # tokens not shown until clause 0 passes the check
        checking = rescue

        async def emit(clause: str) -> None:
            nonlocal checking, held
            if checking:
                if escalate.is_deflection(clause):
                    if events is not None and hasattr(events, "aclose"):
                        try:
                            await events.aclose()
                        except Exception:
                            pass
                    raise _Deflected(clause)
                checking = False
                for tk in held:
                    await self.send_json({"type": "token", "turn": turn.id, "text": tk})
                held = []
            await self._emit_clause(turn, clause, allow_tags)

        async def feed(delta: str) -> None:
            nonlocal raw
            raw += delta
            if checking:
                held.append(delta)
            else:
                await self.send_json({"type": "token", "turn": turn.id, "text": delta})
            for clause in chunker.feed(delta):
                await emit(clause)

        if first:
            await feed(escalate.strip_tag(first) if strip_tag else first)
        if events is not None:
            async for ev in events:
                if turn.cancelled:
                    break
                if ev[0] == "text":
                    if turn.ttft_ms is None:
                        turn.ttft_ms = turn.ms()
                    await feed(ev[1])
        if not turn.cancelled:
            tail = chunker.flush()
            if tail:
                await emit(tail)
            for tk in held:                          # short reply that never made a clause
                await self.send_json({"type": "token", "turn": turn.id, "text": tk})
        return raw

    async def _local_reply(self, turn: Turn, first: str, events, *, prefix: str = "", rescue: bool = False,
                           cap: Optional[int] = None) -> None:
        """cap: A14 sentence cap (None = plain-chat rule for this line, 0 = none)."""
        info = None
        if getattr(config, "TALK_RULES", True) or (cap or 0) > 0:
            if prefix:
                first = escalate.strip_tag(first)
            info = {}
            events = talkrules.apply(_prepend(first, events), info=info,
                                     cap=talkrules.plain_cap(turn.user_text) if cap is None else cap)
            first = ""
        try:
            raw = await self._stream_clauses(turn, first, events, strip_tag=bool(prefix) and info is None, rescue=rescue)
        except _Deflected:
            raise
        except Exception as exc:
            await self._llm_failed(turn, exc)
            return
        if turn.cancelled:
            return
        why = getattr(self.e.llm, "reasoning_chars", 0) or 0
        if isinstance(why, int) and why > 0:
            log.warning("turn %d: LLM is thinking (%d chars of reasoning before the reply) — it delays first audio; "
                        "turn reasoning off for the live brain in %s", turn.id, why,
                        self.e.llm.name() if hasattr(self.e.llm, "name") else "LM Studio")
        if info and (info.get("cut") or info.get("dropped_q")):
            log.info("turn %d talk rules: %s", turn.id, " · ".join(x for x in (
                "stopped at the sentence cap" if info.get("cut") else "", "closing question dropped" if info.get("dropped_q") else "") if x))
        reply = clean_for_speech(raw, allow_tags=False)
        turn.reply = (prefix + " " + reply).strip() if prefix else reply
        turn.llm_done = True
        if turn.clauses == 0:
            await self._speak(turn, "I didn't come up with anything to say.")
        else:
            turn.maybe_complete()
        self.history.append({"role": "assistant", "content": reply or raw})
        await self._finish(turn, log_memory=True)

    # ------------------------------------------------------------ Claude (A7)
    async def _say_line(self, turn: Turn, text: str) -> None:
        """One fixed line as the next clause(s) of a turn that keeps going
        (unlike _speak, it doesn't end the turn). Uses the pre-rendered audio
        when the voice settings still match."""
        cached = self.e.tts.cached_line(text) if hasattr(self.e.tts, "cached_line") else None
        await self.send_json({"type": "token", "turn": turn.id, "text": text + " "})
        if cached and not turn.pending:            # nothing still rendering → order is safe
            pcm, audio_s = cached
            self._said = (getattr(self, "_said", "") + " " + text)[-1500:]     # echo check knows cached lines too
            turn.first_clause_ms = turn.first_clause_ms if turn.first_clause_ms is not None else turn.ms()
            seq = turn.clauses
            turn.clauses += 1
            turn.pending.add(seq)
            await self._audio_start(turn)
            await self.on_tts_event(("audio", turn.id, seq, pcm, 0.0, audio_s))
            await self.on_tts_event(("done", turn.id, seq))
            return
        allow_tags = self.e.tts.engine == "turbo"
        chunker = ClauseChunker()
        for clause in chunker.feed(text) + ([chunker.flush()] if chunker.buf.strip() else []):
            if clause:
                await self._emit_clause(turn, clause, allow_tags)

    def _heir(self) -> "Optional[Session]":
        """The newest open session other than this one (a reloaded tab)."""
        live = [x for x in list(getattr(self.e, "sessions", {}).values()) if x is not self and not x.closed]
        return live[-1] if live else None

    def _is_wake(self, text: str) -> bool:
        phrase = (config.WAKE_PHRASE or "").strip().lower()
        if not phrase:
            return False
        norm = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        return phrase in norm

    async def _audio_start(self, turn: Turn) -> None:
        """Tell the client a turn's audio begins (once per turn)."""
        if not turn.audio_started:
            turn.audio_started = True
            await self.send_json({"type": "audio_start", "turn": turn.id, "sample_rate": self.e.tts.sr,
                                  "prebuffer_ms": config.PLAYBACK_PREBUFFER_MS})

    async def _emit_clause(self, turn: Turn, clause: str, allow_tags: bool) -> None:
        spoken = clean_for_speech(clause, allow_tags=allow_tags)
        if len(spoken.strip(" .,!?")) < config.TTS_MIN_CHARS:
            return
        if turn.first_clause_ms is None:
            turn.first_clause_ms = turn.ms()
            turn.clause0_chars = len(spoken)
        self._said = (getattr(self, "_said", "") + " " + spoken)[-1500:]     # echo check for barge-in
        seq = turn.clauses
        turn.clauses += 1
        turn.pending.add(seq)
        await self._audio_start(turn)
        if not self.e.tts.say(turn.id, seq, spoken):
            turn.pending.discard(seq)
            await self.notice("Voice engine is down — restarting it.", "warn")
            turn.maybe_complete()

    async def _play_prerendered(self, turn: Turn, text: str, pcm: bytes, audio_s: float, *, more: bool = False) -> None:
        """Push audio rendered earlier through the normal event path (telemetry,
        speaking_until and the client protocol stay identical). more=True: more
        clauses follow on this turn, so it isn't marked complete here."""
        turn.ttft_ms = turn.first_clause_ms = turn.ms()
        self._said = (getattr(self, "_said", "") + " " + text)[-1500:]         # echo check knows cached lines too
        turn.clauses = 1
        turn.pending.add(0)
        await self._audio_start(turn)
        await self.on_tts_event(("audio", turn.id, 0, pcm, 0.0, audio_s))
        turn.reply = text
        turn.llm_done = not more
        await self.send_json({"type": "token", "turn": turn.id, "text": text + (" " if more else "")})
        await self.on_tts_event(("done", turn.id, 0))

    async def _speak(self, turn: Turn, text: str) -> None:
        """Speak a fixed string (no LLM) through the same clause path."""
        turn.ttft_ms = turn.ttft_ms if turn.ttft_ms is not None else turn.ms()
        chunker = ClauseChunker()
        allow_tags = self.e.tts.engine == "turbo"
        for clause in chunker.feed(text) + ([chunker.flush()] if chunker.buf.strip() else []):
            if clause:
                await self._emit_clause(turn, clause, allow_tags)
        turn.reply = text
        turn.llm_done = True
        await self.send_json({"type": "token", "turn": turn.id, "text": text})
        turn.maybe_complete()

    async def _finish(self, turn: Turn, *, log_memory: bool) -> None:
        await self.send_json({"type": "reply", "turn": turn.id, "text": turn.reply, **({"work": True} if turn.work else {})})
        if turn.pending:
            await self.set_state("speaking", turn=turn.id)
        await turn.complete.wait()
        if turn.cancelled:
            return
        turn.total_ms = turn.ms()
        await self.send_bytes(A.pack(turn.id, turn.clauses, b"", kind=A.KIND_END))
        await self.send_json({"type": "audio_end", "turn": turn.id})
        rtf = (turn.gen_ms / 1000.0 / turn.audio_s) if turn.audio_s else None
        free_gb = None
        try:
            gpu = await asyncio.get_running_loop().run_in_executor(None, self.e.health.gpu_snapshot) if self.e.health else {}   # not the STT thread
            free_gb = gpu.get("free_gb")
        except Exception:
            pass
        rec = {
            "turn": self.turn_no, "id": turn.id, "source": turn.source,
            "text": turn.user_text[:200], "reply_chars": len(turn.reply),
            "stt_ms": None if turn.stt_ms is None else round(turn.stt_ms),
            "ttft_ms": None if turn.ttft_ms is None else round(turn.ttft_ms),
            "first_clause_ms": None if turn.first_clause_ms is None else round(turn.first_clause_ms),
            "first_audio_ms": None if turn.first_audio_ms is None else round(turn.first_audio_ms),
            "total_ms": round(turn.total_ms), "clauses": turn.clauses,
            "audio_s": round(turn.audio_s, 2), "tts_gen_s": round(turn.gen_ms / 1000.0, 2),
            "rtf": None if rtf is None else round(rtf, 3),
            "vram_free_gb": free_gb,
            "engine": getattr(self.e.tts, "engine", None), "clause0_chars": turn.clause0_chars,
            "llm": (self.e.llm.model() if hasattr(getattr(self.e, "llm", None), "model") else None) if not turn.claude else None,
        }
        brain = getattr(self.e, "llm", None)
        if not turn.claude and hasattr(brain, "name"):              # A18: which backend, prompt size, speed
            rec["llm_backend"] = brain.name()
            u = getattr(brain, "last_usage", None)
            if isinstance(u, dict) and u:
                rec["llm_prompt_tok"], rec["llm_tps"] = u.get("prompt_tok"), u.get("tps")
        if turn.claude:
            rec["claude"] = turn.claude
        if turn.recall_ms is not None:
            rec["recall_ms"], rec["recall_hits"] = round(turn.recall_ms), turn.recall_hits
        if turn.vision:
            rec["vision"] = {**turn.vision, "answer_audio_ms": None if turn.answer_audio_ms is None else round(turn.answer_audio_ms)}
        log.info("turn %d done: stt %s ttft %s first_clause %s first_audio %s%s total %.0f ms, %d clauses, %.1fs audio, rtf %s, vram free %s GB",
                 turn.id, rec["stt_ms"], rec["ttft_ms"], rec["first_clause_ms"], rec["first_audio_ms"],
                 f" (clause 0 gen {turn.first_gen_ms:.0f})" if turn.first_gen_ms is not None else "", turn.total_ms,
                 turn.clauses, turn.audio_s, rec["rtf"], free_gb)
        if turn.work:
            rec["work"] = True
        if free_gb is not None and free_gb < 1.5 and not self.working():
            srv = self.e.llm.name() if callable(getattr(self.e.llm, "name", None)) else "LM Studio"
            log.warning("turn %d: only %.1f GB VRAM free — the LLM is starving the voice (rtf %s). "
                        "Use a smaller model in %s.", turn.id, free_gb, rec["rtf"], srv)
            await self.notice(f"GPU memory is nearly full ({free_gb:.1f} GB free). A smaller {srv} model will fix the stalls.", "warn")
        await self.send_json({"type": "metrics", **rec})
        logmod.jsonl("turns", rec)
        if getattr(self.e, "advisor", None) and not turn.work:      # work turns would skew the voice medians
            self.e.advisor.observe(rec)
        if log_memory and turn.user_text and turn.source != "system":
            route = ("live" if turn.claude.get("why") == "live" else "claude") if turn.claude else "local"
            if turn.vision:                                       # A12: the picture itself is never stored
                route = f"{'claude' if turn.claude else 'vision'}-{turn.vision.get('src', 'camera')}"
            await asyncio.get_running_loop().run_in_executor(   # not the STT thread
                None, functools.partial(memory.log_turn, turn.user_text, turn.reply, "work" if turn.work else "",
                                        route=route, barged_in=turn.cancelled, first_audio_ms=turn.first_audio_ms))
        self.last_activity = time.time()

    # ------------------------------------------------------------ TTS events (dispatched by app)
    async def on_tts_event(self, msg: tuple) -> None:
        op = msg[0]
        t = self.turn
        if op == "audio":
            _, turn_id, seq, pcm, gen_ms, audio_s = msg
            if t is None or t.id != turn_id or t.cancelled:
                return
            if t.answer_seq is not None and t.answer_audio_ms is None and seq >= t.answer_seq:
                t.answer_audio_ms = t.ms()             # A12: first audio of the answer, past the filler
            if t.first_audio_ms is None:
                t.first_audio_ms = t.ms()
                self._play_t0 = time.time()
                self._last_turn_id = t.id
                t.first_gen_ms = gen_ms
                await self.set_state("speaking", turn=t.id)
            t.audio_s += audio_s
            t.gen_ms += gen_ms
            self.speaking_until = self._play_t0 + t.audio_s + config.PLAYBACK_PREBUFFER_MS / 1000.0 + 0.4
            if t.greeting:
                self._greet_until = self.speaking_until
            logmod.jsonl("chunks", {"id": t.id, "seq": seq, "gen_ms": round(gen_ms), "audio_s": round(audio_s, 2),
                                    "rtf": round(gen_ms / 1000.0 / audio_s, 3) if audio_s else None})
            await self.send_bytes(A.pack(turn_id, seq, pcm))
        elif op in ("done", "skipped"):
            _, turn_id, seq = msg
            if t is not None and t.id == turn_id:
                t.pending.discard(seq)
                t.maybe_complete()
        elif op == "error":
            _, turn_id, seq, text = msg
            if t is not None and t.id == turn_id:
                log.warning("turn %d clause %d TTS error: %s", turn_id, seq, text)
                t.pending.discard(seq)
                t.maybe_complete()
                await self.notice(f"Voice error: {text[:120]}", "warn")

    # ------------------------------------------------------------ control
    async def handle_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.last_activity = time.time()
        if self.sleeping:
            self.sleeping = False
        await self.start_turn(text=text)

    async def say(self, text: str) -> None:
        await self.start_turn(speak_only=text)

    async def greet(self) -> None:
        """Opening line. Waits out a warm-up still in flight (never queue behind
        it cold), then plays the audio pre-rendered at warm-up — zero generation.
        Falls back to a normal render if settings changed since the warm-up."""
        await self.e.tts.wait_warm(20.0)
        boot = getattr(self.e, "archive_boot", None)          # A10.2b: the interview needs ora.db open
        if boot is not None and not boot.done():
            await asyncio.wait({boot}, timeout=6.0)
        if self.interview_due():
            log.info("interview: due on this launch — it replaces the greeting")
            await self.start_interview(auto=True)
            return
        thread = None
        if config.RECALL_ENABLED and config.MEMORY_ENABLED:
            try:
                thread = await self.loop.run_in_executor(_RECALL_POOL, memory.greeting_thread)
            except Exception:
                log.exception("greeting thread")
        if not config.GREETING_TEXT:
            if thread:
                await self.start_turn(speak_only=thread)
            return
        self._greet_followup = thread or ""
        await self.start_turn(speak_only=config.GREETING_TEXT, greeting=True)

    async def stop(self) -> None:
        await self.abort_turn("stop")

    async def reset(self) -> None:
        await self.abort_turn("reset")
        self._vision_drop_pending()                      # A12: a picture waiting on "send to Claude?" goes too
        self.history = []
        self._seed_rows = []
        self._recall_state = {"last_turn": -10 ** 6, "topics": set()}
        await self.send_json({"type": "reset_done"})

    async def playback_report(self, rec: dict) -> None:
        row = {k: rec.get(k) for k in ("turn", "first_audio_ms", "underruns", "prebuffer_ms", "chunks", "audio_s", "flush_ms",
                                         "gap_ms", "held_ms", "peak", "ctx_state", "ctx_rate")}
        if rec.get("audio_s") is not None:
            lvl = "warning" if (rec.get("gap_ms") or 0) > 250 or (rec.get("peak") is not None and rec["peak"] < 0.02) \
                  or rec.get("ctx_state") not in (None, "running") else "info"
            held = f", held for Claude / the camera {rec['held_ms']} ms" if rec.get("held_ms") else ""
            getattr(log, lvl)("playback turn %s: played %ss, gaps %s ms (%s underruns)%s, peak %s, prebuffer %s ms, ctx %s@%s",
                              rec.get("turn"), rec.get("audio_s"), rec.get("gap_ms"), rec.get("underruns"), held,
                              rec.get("peak"), rec.get("prebuffer_ms"), rec.get("ctx_state"), rec.get("ctx_rate"))
        logmod.jsonl("playback", row)

    # ------------------------------------------------------------ hibernate
    async def _sleep_watch(self) -> None:
        try:
            while not self.closed:
                await asyncio.sleep(15)
                mins = config.HIBERNATE_MINUTES
                if mins > 0 and not self.sleeping and self.turn is None and self.mic_on and not self.painting() \
                        and not self.working() \
                        and time.time() - self.last_activity > mins * 60:
                    self.sleeping = True
                    log.info("hibernating after %d idle minutes", mins)
                    if self._iv() is not None and self._iv().active:
                        self._iv().stop()              # A10.2b: picks up on the next start / "continue the interview"
                    await self.notice(f"Sleeping. Say \"{config.WAKE_PHRASE}\" to wake me.")
                    await self.set_state("sleeping")
        except asyncio.CancelledError:
            pass

    # ------------------------------------------------------------ teardown
    async def close(self) -> None:
        self.closed = True
        iv = self._iv()
        if iv is not None and iv.active and getattr(self.e, "sessions", {}) and \
                all(x is self or x.closed for x in self.e.sessions.values()):
            iv.stop()                                   # A10.2b: resumes on the next greet
        try:
            await self.abort_turn("disconnect")
        except Exception:
            pass
        self._vision_drop_pending()                      # A12: never keep a picture past the session
        self._sleep_task.cancel()
        self.vad.stop()
