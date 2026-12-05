"""
A8 image generation: spot the request, expand it with the local 8B, hand the
GPU to ComfyUI, paint, hand the GPU back.

parse()      — is this utterance an image request? (deterministic, no LLM)
rewrite()    — 8B turns "a fox in the snow" into a full scene description
size_for()   — aspect ratio → width/height at IMAGE_MEGAPIXELS, multiples of 16
fill()       — the API workflow with prompt / size / seed / steps / source set
Handoff      — brain unload (Ollama / LM Studio) + voice park, and back (back always runs)
paint()      — the whole job; one `image done` log line + logs/images.jsonl
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import config
from .comfy import ComfyClient, ComfyError, output_path
from .llm import server_name

log = logging.getLogger("ora.image")

WORKFLOWS = Path(__file__).resolve().parent / "workflows"

# ---------------------------------------------------------------- parse ----
_NOUN = r"(?:image|picture|pic|photo|photograph|drawing|painting|illustration|poster|logo|wallpaper|portrait|render|artwork|sketch)"
_T2I = [
    re.compile(rf"\b(?:make|create|generate|draw|paint|render|produce|design|give)\s+(?:me\s+|us\s+)?(?:an?\s+|another\s+|one\s+more\s+)?(?:\w+\s+){{0,2}}{_NOUN}\b\s*(?:of|showing|with|where|that\s+shows)?\s*(?P<what>.*)", re.I),
    re.compile(rf"\b(?:show|let)\s+me\s+(?:see\s+)?(?:an?\s+)?{_NOUN}\s+of\s+(?P<what>.+)", re.I),
    # Whisper often hears "Make an image" as "Making an image" — -ing forms only at the start of the utterance
    re.compile(rf"^(?:\w+,?\s+){{0,2}}?(?:making|creating|generating|drawing|painting|rendering|designing)\s+(?:me\s+|us\s+)?(?:an?\s+|another\s+)?(?:\w+\s+){{0,2}}{_NOUN}\b\s*(?:of|showing|with|where|that\s+shows)\s*(?P<what>.*)", re.I),
    # "I want / I'd like / can I get an image of …"
    re.compile(rf"\b(?:i\s+(?:want|need|would\s+like)|i'd\s+like|(?:can|could|may)\s+i\s+(?:get|have|see))\s+(?:an?\s+|another\s+)?(?:\w+\s+){{0,2}}{_NOUN}\s+of\s+(?P<what>.+)", re.I),
    # bare "paint/draw a …" — article required and "the" excluded: "draw the curtains", "draw the line"
    re.compile(r"^(?:\w+,?\s+){0,2}?(?:please\s+)?(?:paint|draw|sketch)\s+(?:me\s+|us\s+)?(?P<what>(?:an?|some)\s+.+)", re.I),
]
# idioms the bare "draw/paint a …" pattern must not take as art requests
_IDIOM = re.compile(r"^(?:an?|some)\s+(?:conclusion|bath|line|blank|crowd|breath|card|straw|lot|distinction|comparison|parallel|"
                    r"salary|pension|paycheck|check|cheque|bead|gun|weapon|sword|picture\s+for\s+me\s+of\s+how)\b", re.I)

_EDIT = [
    re.compile(rf"\b(?:change|edit|modify|update|tweak|fix|alter|redo)\s+(?:the|that|this|my|your)?\s*(?:last\s+)?(?:{_NOUN}|one)\b\s*(?:so\s+(?:that\s+)?|to\s+|and\s+|by\s+)?(?P<what>.*)", re.I),
    re.compile(rf"\bin\s+(?:the|that|this)\s+{_NOUN}\s*,?\s*(?P<what>(?:make|change|add|remove|replace|turn|put).+)", re.I),
]
_EDIT_WEAK = re.compile(r"^\s*(?:now\s+|ok(?:ay)?\s*,?\s*|and\s+)?(?P<what>(?:make\s+it|make\s+(?:the|her|him|his|its)\s+\w+|add|remove|replace|turn\s+(?:it|the)|change\s+(?:the|her|his|its)|give\s+(?:it|her|him))\b.+)", re.I)
_ASPECT = [
    (re.compile(r"\b(\d{1,2})\s*(?::|by|x|to)\s*(\d{1,2})\b(?=.*\b(?:ratio|aspect)\b)|\b(\d{1,2})\s*:\s*(\d{1,2})\b", re.I), None),
    (re.compile(r"\b(?:ultra[- ]?wide|cinematic|widescreen|panorama|panoramic|desktop wallpaper|banner)\b", re.I), "16:9"),
    (re.compile(r"\b(?:phone wallpaper|phone background|story|stories|reel)\b", re.I), "9:16"),
    (re.compile(r"\b(?:landscape|wide|horizontal)\b", re.I), "3:2"),
    (re.compile(r"\b(?:portrait orientation|tall|vertical|poster)\b", re.I), "2:3"),
    (re.compile(r"\b(?:square|icon|logo|avatar|album cover|profile pic(?:ture)?)\b", re.I), "1:1"),
]
_TAIL = re.compile(r"\s*(?:,\s*)?(?:please|for me|thanks|thank you|right now|real quick)\s*[.!?]*\s*$", re.I)


@dataclass
class Intent:
    kind: str                 # "t2i" | "edit"
    what: str                 # the description / the change, as spoken
    aspect: str               # "3:2" etc.
    weak: bool = False        # edit phrased without naming the image ("make it bluer") — only valid right after one


def _clean(what: str) -> str:
    w = (what or "").strip().strip(" ,.:;-")
    prev = None
    while prev != w:
        prev, w = w, _TAIL.sub("", w).strip(" ,.:;-")
    return w


def aspect_of(text: str) -> str:
    if config.IMAGE_ASPECT and config.IMAGE_ASPECT != "auto":
        return config.IMAGE_ASPECT
    for rx, val in _ASPECT:
        m = rx.search(text or "")
        if not m:
            continue
        if val:
            return val
        a, b = [g for g in m.groups() if g][:2]
        a, b = int(a), int(b)
        if 1 <= a <= 21 and 1 <= b <= 21 and 0.3 <= a / b <= 3.5:
            return f"{a}:{b}"
    return "1:1"


def parse(text: str, *, have_image: bool = False) -> Optional[Intent]:
    """Image request in this utterance? Explicit requests always count; a bare
    "make it bluer" only counts when an image was just made (have_image)."""
    t = (text or "").strip()
    if not t or t.endswith("?") and not re.search(r"\b(?:can|could|would|will)\s+you\b", t, re.I):
        return None
    for rx in _EDIT:
        m = rx.search(t)
        if m and _clean(m.group("what")):
            return Intent("edit", _clean(m.group("what")), aspect_of(t))
    for k, rx in enumerate(_T2I):
        m = rx.search(t)
        if m:
            what = _clean(m.group("what"))
            if k == len(_T2I) - 1 and _IDIOM.match(what):
                continue
            if len(what) >= 3:
                return Intent("t2i", what, aspect_of(t))
    if have_image:
        m = _EDIT_WEAK.search(t)
        if m and _clean(m.group("what")):
            return Intent("edit", _clean(m.group("what")), aspect_of(t), weak=True)
    return None


# ---------------------------------------------------------------- sizes ----
def size_for(aspect: str, megapixels: Optional[float] = None) -> tuple[int, int]:
    mp = float(megapixels or config.IMAGE_MEGAPIXELS)
    try:
        a, b = [float(x) for x in aspect.split(":")]
        r = a / b
    except Exception:
        r = 1.0
    px = mp * 1024 * 1024
    w = round(math.sqrt(px * r) / 16) * 16
    h = round(math.sqrt(px / r) / 16) * 16
    return max(256, min(2048, w)), max(256, min(2048, h))


# -------------------------------------------------------------- rewrite ----
REWRITE_T2I = """You turn a short spoken image request into one paragraph that describes the finished image as if you were looking at it. You are an observer reporting what is in the frame.

Keep everything the user fixed exactly: every named object, count, colour, position, and any text they want shown (copy text strings exactly, in straight double quotes). Decide everything they left open.

Write in this order:
1. One opening sentence naming the medium and style (photograph, illustration, watercolour, 3D render, poster…), the subject, and the background.
2. The background and setting.
3. The main subject: placement in the frame, pose or shape, materials, colours with modifiers (deep navy, pale cream, weathered wood).
4. Supporting elements, each with a position (upper-left, along the bottom, behind the subject…).
5. Text: ONLY if the user asked for specific words to appear, describe them with position, weight and colour. Otherwise the image contains no words at all — no titles, captions, signs, slogans, logos or lettering — and you never mention text.
6. One sentence on the lighting: source, direction, quality, shadows.
7. One closing sentence on the overall composition, palette and mood.

Rules: present tense, third person, no "you", no instructions, no quality words like masterpiece/8K/highly detailed, no brand names unless the user said one, no aspect ratio or resolution. About {words} words. English.

Reply with the paragraph only — no preamble, no quotes around it, no labels, no markdown."""

REWRITE_EDIT = """You rewrite a spoken request to change an existing image into one clear, specific editing instruction for an image editor that can see the image. State exactly what changes and what must stay the same (subject, composition, style, lighting) unless the user asked to change those. One to three sentences, imperative ("Change…", "Replace…", "Add…"), English. Reply with the instruction only."""

_LABEL = re.compile(r"^\s*(?:here(?:'s| is)[^:\n]*:|description:|prompt:|image prompt:)\s*", re.I)


_WANTS_TEXT = re.compile(r"[\"“”]|\b(?:says?|saying|reads?|reading|text|words?|caption|title[ds]?|headline|label(?:led)?|lettering|spell(?:s|ing)?|written|logo|sign)\b", re.I)
_TEXT_SENTENCE = re.compile(r"[^.!?]*(?:[\"“][^\"”]{1,80}[\"”]|\b(?:text|lettering|headline|caption|title|slogan|typography|font)\b)[^.!?]*[.!?]\s*", re.I)


def strip_invented_text(prompt: str, request: str) -> str:
    """The 8B likes to add slogans ("Get Down, Bunny!") nobody asked for, and
    Qwen renders them. Drop sentences that introduce text unless the request
    asked for words."""
    if _WANTS_TEXT.search(request or ""):
        return prompt
    out = re.sub(r"\s{2,}", " ", _TEXT_SENTENCE.sub(" ", prompt)).strip()
    return out if len(out) >= len(prompt) // 2 else prompt


def _tidy(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^```\w*|```$", "", t).strip()
    t = _LABEL.sub("", t).strip()
    if len(t) > 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return re.sub(r"\s*\n\s*", " ", t)


async def rewrite(llm, intent: Intent, *, timeout: float = 45.0) -> tuple[str, float]:
    """(prompt, ms). Falls back to the spoken words if the 8B fails or rambles empty."""
    if not config.IMAGE_REWRITE:
        return intent.what, 0.0
    t0 = time.time()
    if intent.kind == "edit":
        msgs = [{"role": "system", "content": REWRITE_EDIT}, {"role": "user", "content": intent.what}]
        max_tokens = 160
    else:
        words = int(config.IMAGE_REWRITE_WORDS)
        msgs = [{"role": "system", "content": REWRITE_T2I.replace("{words}", str(words))},
                {"role": "user", "content": intent.what}]
        max_tokens = int(words * 1.8) + 60
    try:
        out = _tidy(await llm.complete(msgs, max_tokens=max_tokens, temperature=0.6, timeout=timeout))
    except Exception as exc:
        log.warning("image prompt rewrite failed (%s) — using the request as spoken", exc)
        out = ""
    ms = (time.time() - t0) * 1000.0
    if len(out) < max(12, len(intent.what) // 2):
        return intent.what, ms
    if intent.kind == "t2i":
        out = strip_invented_text(out, intent.what)
    return out, ms


# ------------------------------------------------------------- workflow ----
def load_workflow(kind: str) -> dict:
    name = "qwen_image_21_edit.api.json" if kind == "edit" else "qwen_image_21_t2i.api.json"
    return json.loads((WORKFLOWS / name).read_text(encoding="utf-8"))


def fill(kind: str, prompt: str, *, width: int, height: int, seed: Optional[int] = None,
         steps: Optional[int] = None, source: Optional[str] = None, prefix: Optional[str] = None) -> dict:
    wf = copy.deepcopy(load_workflow(kind))
    wf["452"]["inputs"]["prompt"] = prompt
    ks = wf["458"]["inputs"]
    ks["seed"] = int(seed if seed is not None else random.randint(0, 2 ** 50))
    ks["steps"] = int(steps or config.IMAGE_STEPS)
    wf["461"]["inputs"]["filename_prefix"] = prefix or f"{config.IMAGE_SUBFOLDER}/ora"
    if kind == "edit":
        if not source:
            raise ValueError("edit needs a source image")
        wf["470"]["inputs"]["image"] = source
        wf["452"]["inputs"]["resolution"] = int(config.IMAGE_EDIT_RESOLUTION)
    else:
        wf["456"]["inputs"]["width"], wf["456"]["inputs"]["height"] = int(width), int(height)
    return wf


def source_ref(ref: dict) -> str:
    """LoadImage name for an image ComfyUI already has — an ORA output is read
    in place with the ' [output]' annotation, no upload."""
    sub = ref.get("subfolder") or ""
    name = f"{sub}/{ref['filename']}" if sub else ref["filename"]
    typ = ref.get("type", "output")
    return name if typ == "input" else f"{name} [{typ}]"


# -------------------------------------------------------------- hand-off ----
@dataclass
class Handoff:
    """Give ComfyUI the GPU: unload the brain's model(s), park the voice on the
    CPU. back() reverses it and is safe to call twice or after a failed out()."""
    llm: Any
    tts: Any
    comfy: Optional[ComfyClient] = None
    unloaded: list = field(default_factory=list)
    parked: bool = False
    out_ms: float = 0.0
    back_ms: float = 0.0
    notes: list = field(default_factory=list)
    _back_done: bool = False
    _out_called: bool = False          # cancelled during the rewrite → ComfyUI was never touched
    _llm_out: bool = False             # A18 R2: out() unloaded the brain (even if nothing was loaded)

    async def out(self) -> None:
        self._out_called = True
        if not config.IMAGE_FREE_VRAM:
            return
        t0 = time.time()
        if config.IMAGE_UNLOAD_LLM:
            self._llm_out = True
            r = await self.llm.unload_all()
            self.unloaded = r.get("unloaded", [])
            if not r.get("ok"):
                self.notes.append(f"{server_name(self.llm)}: {r.get('error')}")
                log.warning("hand-off: %s", r.get("error"))
        p = await self.tts.park(True, owner="paint")
        self.parked = bool(p.get("ok"))
        if not self.parked:
            self.notes.append(f"voice: {p.get('error')}")
            log.warning("hand-off: voice not parked: %s", p.get("error"))
        self.out_ms = (time.time() - t0) * 1000.0
        log.info("hand-off out in %.0f ms — LLM unloaded: %s, voice parked: %s", self.out_ms,
                 ", ".join(i["model"] for i in self.unloaded) or "none", self.parked)

    async def back(self) -> None:
        if self._back_done:
            return
        self._back_done = True
        t0 = time.time()
        steps = []
        if self.comfy is not None and self._out_called:
            t = time.time()
            await self.comfy.free()
            # /free only queues the unload; ComfyUI does it on its worker thread. Reloading
            # LM Studio before the VRAM is really free cost 147 s on 2026-10-07 (bench run 2).
            vram = await self._wait_vram()
            steps.append(f"comfy free {(time.time() - t) * 1000:.0f} ms (VRAM free {vram if vram is not None else '?'} GB)")
        if self.parked:                                # voice first: ORA can speak again sooner
            t = time.time()
            p = await self.tts.park(False, owner="paint")
            if not p.get("ok"):
                log.error("hand-off back: voice restore failed: %s", p.get("error"))
            self.parked = False
            steps.append(f"voice {(time.time() - t) * 1000:.0f} ms")
        srv = server_name(self.llm)
        if self.unloaded:
            t = time.time()
            r = await self.llm.reload(self.unloaded)
            if not r.get("ok"):
                log.error("hand-off back: %s reload failed: %s", srv, r.get("error"))
            steps.append(f"{srv} reload {(time.time() - t) * 1000:.0f} ms")
        elif self._llm_out and str(getattr(self.llm, "key", "")) == "ollama":
            # A18 R2: nothing was loaded on the way out — Ollama still gets the live brain back
            # (unload_all parked it, so the health probe wouldn't re-warm it on its own)
            t = time.time()
            r = await self.llm.warm(why="painting done")
            if not r.get("ok"):
                log.error("hand-off back: %s warm failed: %s", srv, r.get("error"))
            steps.append(f"{srv} warm {(time.time() - t) * 1000:.0f} ms")
        self.back_ms = (time.time() - t0) * 1000.0
        log.info("hand-off back in %.0f ms — %s", self.back_ms, ", ".join(steps) or "nothing to restore")

    async def _wait_vram(self):
        """Poll ComfyUI until it reports IMAGE_VRAM_RESTORE_GB free (or the wait runs out)."""
        want = float(config.IMAGE_VRAM_RESTORE_GB)
        end = time.time() + float(config.IMAGE_FREE_WAIT_S)
        gb = None
        while True:
            gb = await self.comfy.vram_free_gb()
            if gb is None or gb >= want or time.time() >= end:
                break
            await asyncio.sleep(0.5)
        if gb is not None and gb < want:
            log.warning("hand-off back: ComfyUI still holds VRAM after %ss (%.1f GB free, want %.1f)",
                        config.IMAGE_FREE_WAIT_S, gb, want)
        return gb


# ----------------------------------------------------------------- job ----
StatusFn = Callable[[dict], Any]


async def _emit(fn: Optional[StatusFn], ev: dict) -> None:
    if fn is None:
        return
    try:
        r = fn(ev)
        if asyncio.iscoroutine(r):
            await r
    except Exception as exc:
        log.debug("image status callback failed: %s", exc)


async def paint(intent: Intent, *, llm, tts, comfy: ComfyClient, source: Optional[str] = None,
                source_file: Optional[Path] = None, ready: Optional[Callable[[], Any]] = None,
                on_status: Optional[StatusFn] = None, seed: Optional[int] = None) -> dict:
    """Run one image job end to end. Never leaves the GPU handed off.
    source      — LoadImage name ComfyUI already has (an ORA output) for edits
    source_file — a local image (dropped into Talk) uploaded once ComfyUI is up
    ready       — awaited before the hand-off, so "Painting now" finishes rendering
                  before the voice parks (the rewrite overlaps it)
    Cancelling the task is a clean stop: {"ok": False, "cancelled": True}, GPU restored.
    Returns {"ok", "file", "ref", "prompt", "width", "height", "seconds", ...}
    or {"ok": False, "error"}."""
    t0 = time.time()
    w, h = size_for(intent.aspect)
    res: dict = {"ok": False, "kind": intent.kind, "request": intent.what, "aspect": intent.aspect,
                 "width": w, "height": h}
    hand = Handoff(llm, tts, comfy)
    try:
        await _emit(on_status, {"stage": "writing", "kind": intent.kind})
        prompt, rw_ms = await rewrite(llm, intent)          # the 8B is still loaded here
        res.update(prompt=prompt, rewrite_ms=round(rw_ms))
        if ready is not None:
            r = ready()
            if asyncio.iscoroutine(r):
                await r
        await _emit(on_status, {"stage": "handoff"})
        await hand.out()
        await comfy.ensure_running(on_status=lambda s: _emit(on_status, {"stage": "starting"}))
        if source_file is not None:
            source = await comfy.upload(Path(source_file).read_bytes(), Path(source_file).name)
            res["source"] = source
        wf = fill(intent.kind, prompt, width=w, height=h, seed=seed, source=source)
        res["seed"] = wf["458"]["inputs"]["seed"]
        await _emit(on_status, {"stage": "painting", "step": 0, "steps": wf["458"]["inputs"]["steps"]})

        async def prog(ev):
            if ev["kind"] == "progress":
                await _emit(on_status, {"stage": "painting", "step": ev["step"], "steps": ev["steps"]})
            elif ev["kind"] == "waiting":
                await _emit(on_status, {"stage": "painting", "elapsed": ev["elapsed"]})

        out = await comfy.run(wf, on_progress=prog)
        ref = out["images"][0]
        res.update(ok=True, ref=ref, file=str(output_path(ref)), prompt_id=out["prompt_id"], comfy_s=out["seconds"])
        res["vram_free_gb_at_finish"] = await comfy.vram_free_gb()
    except asyncio.CancelledError:
        res.update(error="cancelled", cancelled=True)
        task = asyncio.current_task()
        if task is not None and hasattr(task, "uncancel"):
            task.uncancel()                             # handled here — later timeouts in back() must still work
        log.info("image cancelled at %.1f s", time.time() - t0)
    except ComfyError as exc:
        res["error"] = str(exc)
    except Exception as exc:
        log.exception("image job failed")
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        await _emit(on_status, {"stage": "restoring"})
        try:
            await hand.back()
        except Exception as exc:
            log.exception("hand-off back failed")
            res.setdefault("error", f"restore failed: {exc}")
    res.update(seconds=round(time.time() - t0, 1), handoff_out_ms=round(hand.out_ms), handoff_back_ms=round(hand.back_ms))
    if hand.notes:
        res["notes"] = hand.notes
    if res["ok"]:
        log.info("image done: %s %dx%d, %d steps, %.1f s total (comfy %.1f s, rewrite %.1f s, hand-off out %.1f s / back %.1f s) → %s",
                 intent.kind, w, h, config.IMAGE_STEPS, res["seconds"], res.get("comfy_s", 0), res["rewrite_ms"] / 1000,
                 hand.out_ms / 1000, hand.back_ms / 1000, res["file"])
    else:
        log.warning("image failed after %.1f s: %s", res["seconds"], res.get("error"))
    _journal(res)
    await _emit(on_status, {"stage": "done" if res["ok"] else ("cancelled" if res.get("cancelled") else "failed"), "result": res})
    return res


def _journal(res: dict) -> None:
    try:
        p = config.ROOT / "logs" / "metrics" / "images.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        row = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), **{k: v for k, v in res.items() if k != "ref"}}
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as exc:
        log.debug("images.jsonl write failed: %s", exc)
