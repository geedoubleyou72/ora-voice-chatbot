"""A12 V0 bench — one picture through LM Studio's live brain.

Measures, with ORA running beside it: does the loaded model take images,
prompt tokens per picture, time to first token vs a text-only baseline,
total time, and free VRAM (lowest seen while it answers).

Pictures: the monitor under the mouse at 768 px and 1536 px, plus the newest
ComfyUI picture (stand-in for a camera photo) at 768 px. The downscaled
pictures are kept in logs/vision_check/ so Claude can check the answers —
move that folder to _to_delete/ afterwards.

Output: console + logs/vision_check.txt
"""
from __future__ import annotations

import base64
import ctypes
import io
import json
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

import httpx
from PIL import Image, ImageGrab

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "logs" / "vision_check"
REPORT = ROOT / "logs" / "vision_check.txt"
BASE = "http://localhost:1234"
PREFER = ("qwen3.5-9b", "qwen3.5", "qwen")

SCREEN_Q = "What app or page is on this screen, and what does the largest heading or title text say? Two sentences."
PHOTO_Q = "What do you see in this picture? Two sentences."

_lines: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    _lines.append(msg)


# ---------------------------------------------------------------- capture
class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


def monitor_under_mouse() -> tuple[int, int, int, int]:
    """Virtual-screen rect (physical pixels) of the monitor the mouse is on."""
    u = ctypes.windll.user32
    try:
        u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))   # per-monitor v2 → physical px, same as Pillow's grab
    except Exception:
        pass
    pt = wintypes.POINT()
    u.GetCursorPos(ctypes.byref(pt))
    u.MonitorFromPoint.restype = wintypes.HMONITOR
    h = u.MonitorFromPoint(pt, 2)                               # MONITOR_DEFAULTTONEAREST
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(mi)
    u.GetMonitorInfoW(h, ctypes.byref(mi))
    r = mi.rcMonitor
    return r.left, r.top, r.right, r.bottom


def grab_screen() -> Image.Image:
    return ImageGrab.grab(bbox=monitor_under_mouse(), all_screens=True).convert("RGB")


def newest_comfy_picture() -> Path | None:
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Comfy-Desktop" / "ComfyUI-Shared" / "output"
    if not base.is_dir():
        return None
    pics = [p for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp") for p in base.rglob(ext)]
    return max(pics, key=lambda p: p.stat().st_mtime) if pics else None


def shrink(im: Image.Image, px: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((px, px), Image.LANCZOS)
    return im


def jpeg_b64(im: Image.Image, name: str) -> tuple[str, int]:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    data = buf.getvalue()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_bytes(data)
    return base64.b64encode(data).decode("ascii"), len(data)


# ---------------------------------------------------------------- VRAM
def vram_free_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3, creationflags=0x08000000).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class VramWatch:
    def __init__(self):
        self.low: int | None = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = vram_free_mb()
            if v is not None:
                self.low = v if self.low is None else min(self.low, v)
            self._stop.wait(0.15)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=4)


# ---------------------------------------------------------------- LM Studio
def pick_model(client: httpx.Client) -> tuple[str, str] | None:
    r = client.get(f"{BASE}/api/v0/models", timeout=10)
    r.raise_for_status()
    loaded = [m for m in r.json().get("data", []) if m.get("state") == "loaded" and m.get("type") in ("llm", "vlm")]
    if not loaded:
        return None
    for want in PREFER:
        for m in loaded:
            if want in m["id"].lower() and m.get("type") == "vlm":
                return m["id"], m["type"]
    vl = [m for m in loaded if m.get("type") == "vlm"]
    m = (vl or loaded)[0]
    return m["id"], m.get("type", "?")


def ask(client: httpx.Client, model: str, question: str, b64: str | None) -> dict:
    content = question if b64 is None else [
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]
    body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": True,
            "max_tokens": 200, "temperature": 0.2, "stream_options": {"include_usage": True}}
    res = {"ttft_ms": None, "total_ms": None, "text": "", "reasoning": 0, "prompt_tokens": None,
           "completion_tokens": None, "error": None, "vram_low": None}
    t0 = time.perf_counter()
    try:
        with VramWatch() as vw, client.stream("POST", f"{BASE}/v1/chat/completions", json=body, timeout=120) as r:
            if r.status_code != 200:
                res["error"] = f"HTTP {r.status_code}: {r.read().decode('utf-8', 'replace')[:300]}"
                return res
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except ValueError:
                    continue
                if j.get("usage"):
                    res["prompt_tokens"] = j["usage"].get("prompt_tokens")
                    res["completion_tokens"] = j["usage"].get("completion_tokens")
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("reasoning_content") or d.get("reasoning"):
                        res["reasoning"] += len(d.get("reasoning_content") or d.get("reasoning") or "")
                    if d.get("content"):
                        if res["ttft_ms"] is None:
                            res["ttft_ms"] = round((time.perf_counter() - t0) * 1000)
                        res["text"] += d["content"]
        res["vram_low"] = vw.low
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"[:300]
    res["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return res


def show(label: str, r: dict, size: str = "") -> None:
    if r["error"]:
        say(f"  {label:<22} FAILED  {r['error']}")
        return
    say(f"  {label:<22} {size:<12} prompt {r['prompt_tokens']!s:>5} tok · first token {r['ttft_ms']!s:>5} ms · "
        f"total {r['total_ms']:>5} ms · VRAM free low {r['vram_low']!s} MB"
        + (f" · THINKING {r['reasoning']} chars" if r["reasoning"] else ""))
    say(f"  {'':<22} answer: {' '.join(r['text'].split())[:400]}")


def main() -> int:
    say(f"A12 V0 vision bench — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    client = httpx.Client()
    try:
        picked = pick_model(client)
    except Exception as exc:
        say(f"LM Studio not reachable at {BASE}: {exc}")
        return 2
    if not picked:
        say("Nothing loaded in LM Studio — load qwen3.5-9b and run this again.")
        return 2
    model, mtype = picked
    say(f"model: {model} (type {mtype})" + ("" if mtype == "vlm" else "  ← NOT a vision model; pictures will fail"))
    say(f"VRAM free before: {vram_free_mb()} MB")
    say("")

    shot = grab_screen()
    say(f"screen: monitor under the mouse {shot.width}x{shot.height}")
    cases = []
    for px in (768, 1536):
        im = shrink(shot, px)
        b64, n = jpeg_b64(im, f"screen_{px}.jpg")
        cases.append((f"screen {px}", SCREEN_Q, b64, f"{im.width}x{im.height}"))
    pic = newest_comfy_picture()
    if pic:
        im = shrink(Image.open(pic).convert("RGB"), 768)
        b64, n = jpeg_b64(im, "photo_768.jpg")
        cases.append(("photo 768", PHOTO_Q, b64, f"{im.width}x{im.height}"))
        say(f"photo: {pic.name}")
    else:
        say("photo: no ComfyUI picture found — skipped")
    say("")

    say("text-only baseline (same question, no picture):")
    for i in range(2):
        show(f"text #{i + 1}", ask(client, model, SCREEN_Q, None))
    say("")
    worst_low = None
    for label, q, b64, size in cases:
        say(f"{label}:")
        for i in range(2):
            r = ask(client, model, q, b64)
            show(f"{label} #{i + 1}", r, size)
            if r["vram_low"] is not None:
                worst_low = r["vram_low"] if worst_low is None else min(worst_low, r["vram_low"])
        say("")
    say(f"VRAM free after: {vram_free_mb()} MB · lowest during pictures: {worst_low} MB")
    say(f"pictures kept in {OUT_DIR} (move to _to_delete after Claude checks them)")
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:
        say(f"bench crashed: {type(exc).__name__}: {exc}")
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        print(f"\nreport: {REPORT}")
    sys.exit(code)
