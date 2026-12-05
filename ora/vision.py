"""A12 — webcam + screen stills for the live brain.

One picture per turn, held in RAM for that turn only (V3: discard). The webcam
lives in the browser (the server asks the tab for one frame); the screen is
grabbed here with Pillow (monitor under the mouse, physical pixels) so Chrome's
share picker never shows.

Nothing in this module writes a picture to disk.
"""
from __future__ import annotations

import base64
import io
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

from . import config

# ---------------------------------------------------------------- phrases
# Screen first: "can you see my screen" is a screen look, not the camera.
_LEAD = r"^\s*(?:(?:hey|ok(?:ay)?|so|um|uh|alright|yo)[,.!]?\s+)*(?:ora[,.!]?\s+)?(?:(?:please|quick(?:ly)?)[,.]?\s+)?"
_TAIL = r"\s*(?:please|now|right now|real quick|for me|again)?\s*[.!?]*\s*$"
_SCREEN_RX = re.compile(
    r"\b(?:look(?:\s+at)?|check(?:\s+out)?|read|see|scan|glance\s+at)\s+(?:at\s+)?(?:my|the|this)\s+(?:screen|monitor|display|desktop)\b"
    r"|\bwhat(?:'s|\s+is|\s+do\s+you\s+see|\s+can\s+you\s+see)\s+on\s+(?:my|the|this)\s+(?:screen|monitor|display|desktop)\b"
    r"|\bwhat\s+am\s+i\s+looking\s+at\s+on\s+(?:my|the)\s+(?:screen|monitor)\b"
    r"|\b(?:can|could)\s+you\s+see\s+(?:my|the|this)\s+(?:screen|monitor|display|desktop)\b", re.I)
_CAMERA_RX = re.compile(
    r"\b(?:look|have\s+a\s+look|take\s+a\s+look)\s+at\s+(?:this|that|me|it|these|what\s+i'?m\s+\w+)\b"
    r"|\bwhat\s+do\s+you\s+see\b"
    r"|\bwhat\s+can\s+you\s+see\b"
    r"|\b(?:can|could)\s+you\s+see\s+(?:me|this|that|it|these|anything|what\s+i'?m\s+\w+|my\s+\w+|the\s+\w+)\b"
    r"|\bwhat\s+am\s+i\s+(?:holding|wearing|showing\s+you|pointing\s+at)\b"
    r"|\bwhat(?:'s|\s+is)?\s+(?:in\s+my|i'?m|im)\s+holding\b"            # Whisper: "What in my holding?" (V2)
    r"|\bwhat(?:'s|\s+is)\s+(?:this|that)\s+(?:i'?m\s+holding|in\s+my\s+hand)\b"
    r"|\bwhat(?:'s|\s+is)\s+this\s+(?:thing|object|gadget|part|tool)\s*[?.!]*\s*$"
    r"|\b(?:take|have)\s+a\s+look\b(?!\s+at\s+(?:the|my|your|our|this|that)\s+(?:code|problem|issue|idea|plan|question|list|numbers|email|text|message|link|file|doc))", re.I)
_AGAIN_RX = re.compile(_LEAD + r"(?:look\s+again|take\s+another\s+look|have\s+another\s+look|one\s+more\s+look|look\s+one\s+more\s+time|check\s+again)" + _TAIL, re.I)
# Idioms — "I see what you mean", "can you see why …", "what do you see as the risk", "look at this problem: …"
_NOT_RX = re.compile(
    r"\bcan\s+you\s+see\s+(?:why|how|if|whether|where\s+i'?m\s+coming\s+from|a\s+way|the\s+(?:point|problem|issue|logic|appeal|difference))\b"
    r"|\bwhat\s+do\s+you\s+see\s+(?:as|in\s+(?:him|her|them|me|it|that\s+(?:guy|girl|man|woman|person)))\b"
    r"|\bwhat\s+do\s+you\s+see\s+(?:happening|coming|ahead|for\s+the\s+future)\b"
    r"|\b(?:dream|vision|imagine|picture\s+this)\b"
    r"|\bdo\s+you\s+see\s+what\s+i\s+mean\b"
    r"|\bwhat\s+do\s+you\s+see\s+in\s+(?:the|my|our|these|those)\s+(?:data|numbers|results|plan|code|logs?|chart|report|idea|future|stats|trend)s?\b"
    r"|\bcan\s+you\s+see\s+the\s+future\b"
    r"|\bsee\s+(?:me|you|us)\s+(?:tomorrow|today|later|tonight|next|on|at|this|soon|again)\b", re.I)
# with Claude named, "what this is" / "what's this?" means the thing in front of the camera
_CLAUDE_CAMERA_RX = re.compile(r"\bwhat\s+(?:this|that)\s+(?:is|thing\s+is)\s*[?.!]*\s*$|\bwhat(?:'s|\s+is)\s+(?:this|that)(?:\s+thing)?\s*[?.!]*\s*$", re.I)
_CLAUDE_RX = re.compile(r"\bclaude\b", re.I)
_THINK_RX = re.compile(r"\bthink\s+(?:hard|harder|deeply|carefully)\b", re.I)
_LONG_OWN = 12        # "look at this problem: <12+ words of its own>" is a chat line, not a look


@dataclass
class Look:
    src: str              # camera | screen
    question: str         # what goes to the model with the picture
    claude: bool = False  # Grant named Claude (or "think hard") → ask before sending the picture
    again: bool = False   # "look again" — re-capture the last source


def parse(text: str, last_src: str = "camera") -> Optional[Look]:
    """Is this line a request to look? Strict: an idiom or a long sentence that merely
    contains "look at this" stays an ordinary chat line."""
    t = (text or "").strip()
    if not t or len(t) > 400:
        return None
    if _AGAIN_RX.match(t):
        src = last_src if last_src in ("camera", "screen") else "camera"
        return Look(src=src, question=_default_q(src), again=True)
    if _NOT_RX.search(t):
        return None
    claude = bool(_CLAUDE_RX.search(t) or _THINK_RX.search(t))
    m = _SCREEN_RX.search(t)
    src = "screen" if m else None
    if not m:
        m = _CAMERA_RX.search(t) or (_CLAUDE_CAMERA_RX.search(t) if _CLAUDE_RX.search(t) else None)
        src = "camera" if m else None
    if not m:
        return None
    own = t[m.end():].strip(" ,.;:!?—-")
    if len(own.split()) >= _LONG_OWN and not claude:
        return None
    before = t[:m.start()]
    if len(before.split()) > 8:          # the phrase buried deep in a long sentence
        return None
    return Look(src=src, question=t, claude=claude)


def _default_q(src: str) -> str:
    return "What's on my screen?" if src == "screen" else "What do you see?"


# ---------------------------------------------------------------- the model's brief
# Rides on the picture's own message (not the system prompt): the system prompt and history stay
# byte-identical → LM Studio's prompt cache still hits, and the rule sits right next to the picture.
# V2 (2026-10-12): with the brief in the system prompt the 9B answered in 4–6 sentences and wove
# profile lines (habits, health) into what it "saw".
SYSTEM_HINT = {
    "camera": ("[Picture from Grant's webcam, taken just now — it's attached.] Answer only about what is actually "
               "visible in this picture, in one or two short spoken sentences. Name the main thing first. Do not "
               "guess about his habits, health, mood, drinking or plans, and don't bring in anything you remember "
               "about him unless he asks. If it's too dark or blurry to tell, say so in one sentence."),
    "screen": ("[Screenshot of Grant's screen, taken just now — it's attached.] Answer only about what is actually on "
               "the screen, in one or two short spoken sentences: which app or page, and the main thing on it. Don't "
               "read out long text unless he asks, and don't bring in anything you remember about him."),
}
CLAUDE_HINT = {
    "camera": "The attached picture was taken just now with Grant's webcam. Answer for the ear: short, plain sentences.",
    "screen": "The attached picture is a screenshot of Grant's screen, taken just now. Answer for the ear: short, plain sentences.",
}


# ---------------------------------------------------------------- pictures
class VisionError(Exception):
    """A capture failed. `spoken` is what ORA says; `kind` goes to the log."""
    def __init__(self, kind: str, spoken: str):
        super().__init__(f"{kind}: {spoken}")
        self.kind, self.spoken = kind, spoken


CAMERA_ERRORS = {
    "NotAllowedError": "The camera is blocked in Chrome. Allow it from the camera icon in the address bar.",
    "SecurityError": "The camera is blocked in Chrome. Allow it from the camera icon in the address bar.",
    "NotFoundError": "I can't find a camera. Plug one in or pick it in Tune, Audio.",
    "OverconstrainedError": "I can't find the camera you picked. Choose it again in Tune, Audio.",
    "NotReadableError": "Another app is using the camera right now.",
    "AbortError": "The camera didn't start. Try again.",
    "timeout": "I couldn't reach the camera.",
    "no_tab": "I couldn't reach the camera.",
    "dark": "The camera picture came back black. Check the lens cover.",
}


@dataclass
class Frame:
    jpeg: bytes
    w: int
    h: int
    src: str
    ms: float = 0.0          # capture time (camera: open → frame in the tab; screen: grab + encode)
    label: str = ""          # camera name / monitor rect

    @property
    def b64(self) -> str:
        return base64.b64encode(self.jpeg).decode("ascii")


def shrink(im, px: int):
    """Longest side ≤ px (never enlarged)."""
    from PIL import Image
    im = im.convert("RGB")
    if max(im.size) > px:
        im = im.copy()
        im.thumbnail((px, px), Image.LANCZOS)
    return im


def encode(im, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def frame_from_b64(data: str, src: str, px: int, *, ms: float = 0.0, label: str = "") -> Frame:
    """A frame the tab sent (base64 JPEG, maybe a data: URL). Checked, re-shrunk if it came in too big."""
    from PIL import Image
    if not isinstance(data, str) or not data:
        raise VisionError("empty", "The camera sent an empty picture.")
    if data.startswith("data:"):
        data = data.split(",", 1)[-1]
    if len(data) * 3 // 4 > int(config.VISION_MAX_FRAME_BYTES):
        raise VisionError("too_big", "The camera picture was too big.")
    try:
        raw = base64.b64decode(data, validate=False)
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception:
        raise VisionError("bad_image", "The camera sent a picture I couldn't read.")
    w, h = im.size
    if max(w, h) > px * 1.05 or im.format != "JPEG":
        im = shrink(im, px)
        raw = encode(im)
        w, h = im.size
    return Frame(jpeg=raw, w=w, h=h, src=src, ms=ms, label=label)


def thumb_url(frame: Frame, px: int = 192) -> str:
    """Small data URL for the caption-band thumbnail (the tab never gets the full screen grab)."""
    from PIL import Image
    im = Image.open(io.BytesIO(frame.jpeg))
    im = shrink(im, px)
    return "data:image/jpeg;base64," + base64.b64encode(encode(im, 70)).decode("ascii")


# ---- screen (Windows) --------------------------------------------------------
def monitor_under_mouse() -> tuple[int, int, int, int]:
    """Virtual-screen rect (physical pixels) of the monitor the mouse is on."""
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

    u = ctypes.windll.user32
    try:
        u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))    # per-monitor v2 → physical px, same as Pillow's grab
    except Exception:
        pass
    pt = wintypes.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    u.MonitorFromPoint.restype = wintypes.HMONITOR
    h = u.MonitorFromPoint(pt, 2)                                # MONITOR_DEFAULTTONEAREST
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(mi)
    u.GetMonitorInfoW(h, ctypes.byref(mi))
    r = mi.rcMonitor
    return r.left, r.top, r.right, r.bottom


def grab_screen(px: Optional[int] = None, *, _grab=None, _rect=None) -> Frame:
    """The monitor under the mouse, longest side ≤ px, JPEG. Blocking — run in an executor.
    `_grab` / `_rect` are test seams."""
    import time
    px = int(px or config.VISION_SCREEN_PX)
    t0 = time.perf_counter()
    try:
        if _grab is None:
            if sys.platform != "win32":
                raise VisionError("not_windows", "Screen capture only works on Windows.")
            from PIL import ImageGrab
            rect = (_rect or monitor_under_mouse)()
            im = ImageGrab.grab(bbox=rect, all_screens=True)
        else:
            rect = (0, 0, 0, 0)
            im = _grab()
        full = im.size
        im = shrink(im, px)
        data = encode(im)
    except VisionError:
        raise
    except Exception as exc:
        raise VisionError(f"grab_failed ({type(exc).__name__}: {str(exc)[:80]})", "I couldn't capture the screen.")
    return Frame(jpeg=data, w=im.size[0], h=im.size[1], src="screen", ms=(time.perf_counter() - t0) * 1000.0,
                 label=f"{full[0]}x{full[1]} at {rect[0]},{rect[1]}")


# ---------------------------------------------------------------- message shapes
def to_content(text: str, frame: Frame) -> list[dict]:
    """OpenAI / LM Studio user content: the words, then the picture."""
    return [{"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + frame.b64}}]


def with_picture(messages: list[dict], frame: Frame, brief: str = "") -> list[dict]:
    """Copy of `messages` with the picture (and `brief`, the vision rules) on the LAST user
    message only. System and history stay byte-identical → LM Studio's prompt cache still hits."""
    out = list(messages)
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            c = out[i].get("content")
            text = c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict))
            if brief:
                text = f"{brief}\n\nGrant: {text}"
            out[i] = {"role": "user", "content": to_content(text, frame)}
            break
    return out


def claude_block(frame: Frame) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": frame.b64}}


# ---------------------------------------------------------------- cost
def claude_image_tokens(w: int, h: int) -> int:
    """Anthropic: about (width × height) / 750 tokens."""
    return int(math.ceil(max(1, w) * max(1, h) / 750.0))


# V2 (2026-10-12): the call billed 4,143 input tokens for 4,453 chars + a 768×432 picture — the
# web-search tool definition adds ~2,400 tokens on every request that offers it.
SEARCH_TOOL_TOKENS = 2400


def cost_estimate(frame: Frame, context_chars: int, model: Optional[str] = None, out_tokens: int = 350,
                  search: bool = False) -> float:
    from . import spend
    u = spend.Usage(input_tokens=claude_image_tokens(frame.w, frame.h) + spend.estimate_tokens(context_chars)
                    + (SEARCH_TOOL_TOKENS if search else 0),
                    output_tokens=int(out_tokens))
    return spend.cost(model or config.A7_MODEL, u)


def spoken_cost(usd: float) -> str:
    if usd < 0.0035:
        return "Well under a cent."
    if usd < 0.0075:
        return "About half a cent."
    if usd < 0.015:
        return "About a cent."
    return f"About {max(2, round(usd * 100))} cents."


# ---------------------------------------------------------------- VRAM (both readings, V0 finding)
def nvidia_free_mb() -> Optional[int]:
    """Device-wide free VRAM per nvidia-smi (torch's mem_get_info disagreed by ~6 GB in V0)."""
    try:
        kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3, **kw).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


# ---------------------------------------------------------------- pre-warm
_WARM_PNG = None


def _warm_frame() -> Frame:
    global _WARM_PNG
    if _WARM_PNG is None:
        from PIL import Image
        _WARM_PNG = encode(Image.new("RGB", (64, 64), (128, 128, 128)), 70)
    return Frame(jpeg=_WARM_PNG, w=64, h=64, src="warm")


async def prewarm(llm) -> Optional[float]:
    """One tiny picture through the live brain so the first real look isn't the cold one
    (V0: 8.7 s first token cold vs ~2.1 s warm). Returns ms, or None (never raises)."""
    import time
    t0 = time.perf_counter()
    try:
        msgs = [{"role": "user", "content": to_content("ok", _warm_frame())}]
        await llm.complete(msgs, max_tokens=1, temperature=0.0, timeout=120.0)
        return (time.perf_counter() - t0) * 1000.0
    except Exception:
        return None
