"""A12 vision turns — "what do you see", "look at my screen", "look again".

Mixin of ora.session.Session; logs as ora.session.

One picture per turn: the camera frame comes from the tab (server asks → the tab
opens the picked camera, waits for exposure, grabs ONE frame, closes the camera,
sends it back), the screen is grabbed here. The picture rides on that turn's last
user message only and is dropped when the turn ends — history, the jsonl, ora.db
and the UI keep the words and a `vision` tag, never pixels. The only longer-lived
copy is the one waiting on "Send this picture to Claude?" (≤ VISION_CLAUDE_ASK_S).
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
from typing import Optional

from .. import config, escalate, memory, memtab, vision
from ..vision import Frame, Look, VisionError
from .base import Turn

log = logging.getLogger("ora.session")



def _server(llm) -> str:
    """A18: "Ollama" / "LM Studio" — whichever runs the brain."""
    n = getattr(llm, "name", None)
    try:
        return str(n() if callable(n) else n or "the model server")
    except Exception:
        return "the model server"

class VisionMixin:
    # ------------------------------------------------------------ state
    def _vs(self) -> dict:
        st = getattr(self, "_vision", None)
        if st is None:
            st = self._vision = {"wait": {}, "deadline": {}, "last_src": "camera", "pending": None, "resume": None, "timer": None, "seq": 0}
        return st

    def _vision_drop_pending(self) -> Optional[dict]:
        st = self._vs()
        p, st["pending"] = st["pending"], None
        h, st["timer"] = st["timer"], None
        if h is not None:
            h.cancel()
        return p

    # ------------------------------------------------------------ routing (called from _turn_body)
    async def _vision_intent(self, turn: Turn, text: str) -> bool:
        """True = handled here. Order: the 20 s timer's own turn → a pending "send to
        Claude?" answer → a new look request."""
        st = self._vs()
        r = st.get("resume")
        if r is not None and turn.source == "text" and text == r["question"]:
            st["resume"] = None
            log.info("turn %d vision: no answer to 'send to Claude?' in %.0f s — answered locally", turn.id, config.VISION_CLAUDE_ASK_S)
            turn.vision = dict(r["meta"])
            await self._vision_local(turn, r["frame"], r["question"])
            return True
        p = st.get("pending")
        if p is not None:
            p = self._vision_drop_pending()
            ans = memtab.yes_no(text)
            if ans in ("yes", "no"):
                turn.user_text = p["question"]
                turn.vision = dict(p["meta"])
                await self.send_json({"type": "vision", "turn": turn.id, "state": "seen", "src": p["frame"].src,
                                      "thumb": p["thumb"], "w": p["frame"].w, "h": p["frame"].h})
                if ans == "yes":
                    log.info("turn %d vision: Grant said yes — picture goes to Claude", turn.id)
                    await self._vision_claude(turn, p["frame"], p["question"])
                else:
                    log.info("turn %d vision: Grant said no — answered locally", turn.id)
                    await self._vision_local(turn, p["frame"], p["question"])
                return True
            log.info("turn %d vision: 'send to Claude?' not answered (%r) — picture dropped, line handled normally",
                     turn.id, (text or "")[:60])
        if not config.VISION_ENABLED:
            return False
        look = vision.parse(text, st["last_src"])
        if look is None:
            return False
        await self._vision_turn(turn, look)
        return True

    # ------------------------------------------------------------ one look
    async def _vision_turn(self, turn: Turn, look: Look) -> None:
        mtype = self.e.llm.model_type() if hasattr(self.e.llm, "model_type") else ""
        claude_ok = look.claude and config.A7_ENABLED
        if mtype == "llm" and not claude_ok:
            model = self.e.llm.model() if hasattr(self.e.llm, "model") else "the loaded model"
            srv = _server(self.e.llm)
            log.info("turn %d vision: %s is text-only (%s says no vision) — can't look", turn.id, model, srv)
            how = "pull qwen3.5:9b (a vision model) in Ollama and pick it in Tune › Brain" if srv == "Ollama" else \
                  "load Qwen 3.5 9B (a vision model) in LM Studio"
            await self.notice(f"{model} can't see pictures — {how}.", "warn")
            await self._speak(turn, f"My current model can't see pictures. Switch to Qwen 3.5 9B in {srv}, then ask again.")
            await self._finish(turn, log_memory=False)
            return
        line = config.VISION_LOOK_LINE or "Let me look."
        await self._say_line(turn, line)
        await self.send_json({"type": "audio_hold", "turn": turn.id})        # the camera wait isn't an audio glitch
        await self.send_json({"type": "vision", "turn": turn.id, "state": "looking", "src": look.src})
        try:
            frame = await self._capture(turn, look.src)
        except VisionError as e:
            if turn.cancelled:
                return
            log.warning("turn %d vision %s failed: %s", turn.id, look.src, e.kind)
            await self.send_json({"type": "vision", "turn": turn.id, "state": "failed", "src": look.src, "error": e.kind})
            await self._say_line(turn, e.spoken)
            turn.reply = f"{line} {e.spoken}"
            turn.llm_done = True
            turn.maybe_complete()
            await self._finish(turn, log_memory=False)
            return
        if turn.cancelled:
            return
        self._vs()["last_src"] = look.src
        luma = _luma(frame)
        turn.vision = {"src": look.src, "w": frame.w, "h": frame.h, "kb": round(len(frame.jpeg) / 1024),
                       "capture_ms": round(frame.ms), "luma": luma, **({"again": True} if look.again else {})}
        thumb = await asyncio.get_running_loop().run_in_executor(None, vision.thumb_url, frame)
        await self.send_json({"type": "vision", "turn": turn.id, "state": "seen", "src": look.src, "thumb": thumb,
                              "w": frame.w, "h": frame.h})
        log.info("turn %d vision: %s %dx%d (%d KB) in %.0f ms%s%s", turn.id, look.src, frame.w, frame.h,
                 len(frame.jpeg) // 1024, frame.ms, f" · {frame.label}" if frame.label else "",
                 f" · luma {luma}" if luma is not None else "")
        if claude_ok:
            await self._vision_ask_claude(turn, frame, look.question, thumb, prefix=line)
            return
        await self._vision_local(turn, frame, look.question, prefix=line)

    async def _capture(self, turn: Turn, src: str) -> Frame:
        if src == "screen":
            return await asyncio.get_running_loop().run_in_executor(None, vision.grab_screen, int(config.VISION_SCREEN_PX))
        st = self._vs()
        fut = asyncio.get_running_loop().create_future()
        st["wait"][turn.id] = fut
        t0 = time.perf_counter()
        sent = False
        try:
            await self.send_json({"type": "look", "turn": turn.id, "src": "camera", "px": int(config.VISION_CAMERA_PX),
                                  "settle_ms": int(config.VISION_SETTLE_MS),
                                  "timeout_ms": int(float(config.VISION_CAPTURE_TIMEOUT_S) * 1000)})
            sent = True
            st["deadline"][turn.id] = time.monotonic() + float(config.VISION_CAPTURE_TIMEOUT_S)
            while True:                                      # the tab may extend it (Chrome's camera prompt is up)
                left = st["deadline"].get(turn.id, 0.0) - time.monotonic()
                if left <= 0:
                    raise VisionError("timeout", vision.CAMERA_ERRORS["timeout"])
                try:
                    obj = await asyncio.wait_for(asyncio.shield(fut), timeout=min(left, 0.5))
                    break
                except asyncio.TimeoutError:
                    continue
            ms = (time.perf_counter() - t0) * 1000.0
            frame = await asyncio.get_running_loop().run_in_executor(
                None, lambda: vision.frame_from_b64(obj.get("data", ""), "camera", int(config.VISION_CAMERA_PX),
                                                    ms=ms, label=str(obj.get("label") or "")[:80]))
            if obj.get("open_ms") is not None:
                log.info("turn %d vision: camera open %s ms · settle %s ms · closed after %s ms", turn.id,
                         obj.get("open_ms"), obj.get("settle_ms"), obj.get("closed_ms"))
            return frame
        finally:
            st["wait"].pop(turn.id, None)
            st["deadline"].pop(turn.id, None)
            if sent and (not fut.done() or fut.cancelled()):   # barge-in / timeout: the tab must close the camera now
                fut.cancel()
                try:
                    await self.send_json({"type": "look_cancel", "turn": turn.id})
                except Exception:
                    pass

    # ------------------------------------------------------------ ws in (from the tab)
    async def look_frame(self, obj: dict) -> None:
        fut = self._vs()["wait"].get(obj.get("turn"))
        if fut is None or fut.done():
            log.info("vision: camera frame for turn %s arrived after the turn moved on — dropped", obj.get("turn"))
            return
        fut.set_result(obj)

    async def look_status(self, obj: dict) -> None:
        """The tab is waiting on Chrome's "allow camera?" prompt — give Grant time to click it."""
        st = self._vs()
        tid = obj.get("turn")
        if tid in st["wait"] and obj.get("state") == "prompt":
            st["deadline"][tid] = time.monotonic() + 30.0
            log.info("vision: turn %s waiting on Chrome's camera permission prompt (up to 30 s)", tid)

    async def look_failed(self, obj: dict) -> None:
        err = str(obj.get("error") or "AbortError")
        log.warning("vision: camera failed in the tab: %s %s", err, str(obj.get("message") or "")[:120])
        fut = self._vs()["wait"].get(obj.get("turn"))
        if fut is None or fut.done():
            return
        fut.set_exception(VisionError(err, vision.CAMERA_ERRORS.get(err, "The camera didn't work. Try again.")))

    # ------------------------------------------------------------ answers
    async def _vision_local(self, turn: Turn, frame: Frame, question: str, *, prefix: str = "", pushed: bool = False) -> None:
        """The live brain answers with the picture on this message only."""
        if not pushed:
            self._push_user(question)                  # history keeps the words, never the picture
        system = memory.compose_system_prompt()           # unchanged → the server's prompt cache; the rules ride on the picture
        messages = vision.with_picture([{"role": "system", "content": system}] + self.history, frame,
                                       brief=vision.SYSTEM_HINT.get(frame.src, vision.SYSTEM_HINT["camera"]))
        turn.answer_seq = turn.clauses
        watch = _VramWatch()
        watch.start()
        t_ask = turn.ms()
        try:
            if hasattr(self.e.llm, "stream_events"):
                events = self.e.llm.stream_events(messages, max_tokens=int(config.VISION_MAX_TOKENS))
            else:
                events = self._llm_events(messages)
        except Exception as exc:
            await watch.stop()
            await self._llm_failed(turn, exc)
            return
        try:                                               # A14 talk rules apply, with the vision cap
            await self._local_reply(turn, "", events, prefix=prefix, cap=int(config.VISION_MAX_SENTENCES))
        finally:
            low = await watch.stop()
        await self._vision_log(turn, t_ask, low)

    async def _vision_ask_claude(self, turn: Turn, frame: Frame, question: str, thumb: str, *, prefix: str) -> None:
        blocked = escalate.gate(len(question) + int(vision.claude_image_tokens(frame.w, frame.h) * 3.5))
        if blocked:
            from ..claude import SPOKEN
            reason = SPOKEN.get(blocked, "")
            log.info("turn %d vision: Claude named but blocked (%s) — answering locally", turn.id, blocked)
            if blocked != "disabled":
                await self.notice(f"Claude: {reason or blocked} I answered from the picture myself.", "warn")
            await self._vision_local(turn, frame, question, prefix=prefix)
            return
        # V2: the estimate said $0.0097, the call cost $0.0221 — count what Claude really gets
        # (its system prompt + the same context rows) and its thinking + answer.
        msgs = escalate.build_context(self.history + [{"role": "user", "content": question}], question,
                                      exclude={id(m) for m in getattr(self, "_seed_rows", [])})
        ctx = len(escalate.claude_system()) + len(vision.CLAUDE_HINT.get(frame.src, "")) + \
            sum(len(m["content"]) for m in msgs if isinstance(m.get("content"), str))
        usd = vision.cost_estimate(frame, ctx, search=bool(escalate.claude_tools()))
        ask = f"Send this picture to Claude? {vision.spoken_cost(usd)}"
        await self._say_line(turn, ask)
        turn.reply = f"{prefix} {ask}".strip()
        turn.llm_done = True
        turn.maybe_complete()
        st = self._vs()
        st["seq"] += 1
        key = st["seq"]
        st["pending"] = {"key": key, "frame": frame, "question": question, "thumb": thumb, "t": time.time(),
                         "meta": dict(turn.vision or {}), "usd": usd}
        loop = asyncio.get_running_loop()
        st["timer"] = loop.call_later(float(config.VISION_CLAUDE_ASK_S), lambda: self._fire(self._vision_ask_expired(key)))
        log.info("turn %d vision: asked to send the picture to Claude (≈ $%.4f) — waiting %.0f s for yes/no",
                 turn.id, usd, config.VISION_CLAUDE_ASK_S)
        await self.send_json({"type": "vision", "turn": turn.id, "state": "ask", "usd": round(usd, 4),
                              "wait_s": float(config.VISION_CLAUDE_ASK_S)})
        await self._finish(turn, log_memory=False)

    async def _vision_ask_expired(self, key: int, tries: int = 0) -> None:
        st = self._vs()
        p = st.get("pending")
        if p is None or p["key"] != key or self.closed:
            return
        if self.turn is not None and tries < 5:          # ORA still talking / a line being handled — check again shortly
            st["timer"] = asyncio.get_running_loop().call_later(2.0, lambda: self._fire(self._vision_ask_expired(key, tries + 1)))
            return
        self._vision_drop_pending()
        if self.turn is not None:
            log.info("vision: 'send to Claude?' expired while busy — picture dropped")
            return
        st["resume"] = p
        await self.start_turn(text=p["question"])

    async def _vision_claude(self, turn: Turn, frame: Frame, question: str) -> None:
        self._push_user(question)

        async def local(t: Turn, kind: str, reason: str, filler: str) -> None:
            if kind != "disabled":
                await self.notice(f"Claude: {reason or kind} I answered from the picture myself.", "warn")
            line = f"{reason} {escalate.FALLBACK_TAIL}".strip() if kind != "disabled" else ""
            if line:
                await self._say_line(t, line)
            await self._vision_local(t, frame, question, prefix=" ".join(x for x in (filler, line) if x), pushed=True)

        turn.answer_seq = turn.clauses + 1             # after "Sending it."
        await self._claude_turn(turn, question, why="vision", image=vision.claude_block(frame),
                                extra_system=vision.CLAUDE_HINT.get(frame.src, ""), local=local, filler="Sending it.")

    async def _vision_log(self, turn: Turn, t_ask: float, nvidia_low: Optional[int]) -> None:
        """One line per vision turn: capture, first token, answer audio, both VRAM readings (V0 finding)."""
        v = turn.vision or {}
        torch_free = None
        try:
            if getattr(self.e, "health", None):
                gpu = await asyncio.get_running_loop().run_in_executor(None, self.e.health.gpu_snapshot)
                torch_free = gpu.get("free_gb")
        except Exception:
            pass
        if turn.vision is not None:
            turn.vision["nvidia_low_mb"] = nvidia_low
        log.info("turn %d vision done: %s %sx%s · capture %s ms · first token %s ms (asked at %.0f) · answer audio %s ms"
                 " (filler audio %s) · VRAM free torch %s GB / nvidia-smi low %s MB",
                 turn.id, v.get("src"), v.get("w"), v.get("h"), v.get("capture_ms"),
                 None if turn.ttft_ms is None else round(turn.ttft_ms), t_ask,
                 None if turn.answer_audio_ms is None else round(turn.answer_audio_ms),
                 None if turn.first_audio_ms is None else round(turn.first_audio_ms), torch_free, nvidia_low)


def _luma(frame: Frame) -> Optional[int]:
    """Mean brightness 0–255 (a covered lens reads ~0) — logged, never blocks."""
    try:
        from PIL import Image, ImageStat
        im = Image.open(io.BytesIO(frame.jpeg)).convert("L")
        im.thumbnail((64, 64))
        return int(ImageStat.Stat(im).mean[0])
    except Exception:
        return None


class _VramWatch:
    """Lowest device-wide free VRAM (nvidia-smi) while the picture is being answered."""
    def __init__(self):
        self.low: Optional[int] = None
        self._task: Optional[asyncio.Task] = None
        self._stop = False

    def start(self) -> None:
        try:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="ora-vision-vram")
        except RuntimeError:
            self._task = None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stop:
            v = await loop.run_in_executor(None, vision.nvidia_free_mb)
            if v is None:
                return
            self.low = v if self.low is None else min(self.low, v)
            await asyncio.sleep(0.4)

    async def stop(self) -> Optional[int]:
        self._stop = True
        if self._task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._task), timeout=3.5)
            except Exception:
                self._task.cancel()
        return self.low
