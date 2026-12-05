"""
A8 I2: the one image desk ORA has. One GPU -> one job at a time, shared by every
browser tab. Sessions hand it an Intent; the Studio runs imagegen.paint() as its
own task (outside the turn, so barge-in / the turn watchdog never kill a job),
relays progress to every client, keeps the image registry behind
/api/image/{id}, and tells the requesting session when it's done so ORA can
speak and answer whatever was said while she painted.

    start()     - check the request (edits need a source), launch the job
    cancel()    - "stop" / the card's Cancel: ComfyUI /interrupt + task cancel;
                  paint() still hands the GPU back
    register_upload() - an image dropped or pasted into Talk becomes the edit source
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import config
from . import imagegen as G
from .comfy import ComfyClient

log = logging.getLogger("ora.studio")

DROP_DIR_NAME = "images"           # <project>/images/dropped/
_MAGIC = [(b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"RIFF", ".webp"), (b"GIF8", ".gif"), (b"BM", ".bmp")]
CANCELLABLE = ("queued", "writing", "handoff", "starting", "painting")


def sniff(data: bytes) -> Optional[str]:
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            if ext == ".webp" and data[8:12] != b"WEBP":
                return None
            return ext
    return None


def spoken_failure(error: str) -> str:
    """One short sentence for the voice; the full error goes to the notice + log."""
    e = (error or "").lower()
    if "isn't running" in e or "auto-start" in e:
        return "I couldn't paint that. ComfyUI isn't running, and auto-start is off."
    if "didn't answer" in e or "exited during start" in e or "python not found" in e:
        return "I couldn't paint that. ComfyUI wouldn't start."
    if "out of memory" in e or "oom" in e:
        return "I couldn't paint that. The graphics card ran out of memory."
    if "rejected the workflow" in e or "not in list" in e:
        return "I couldn't paint that. ComfyUI is missing a model it needs."
    if "timed out" in e:
        return "That image took too long, so I stopped it."
    if "upload" in e:
        return "I couldn't hand your picture to ComfyUI."
    return "I couldn't paint that one. The details are on screen."


class Studio:
    def __init__(self, engines):
        self.e = engines
        self.comfy = ComfyClient()
        self.job: Optional[dict] = None
        self.images: dict[str, dict] = {}       # id -> {file, kind, request, prompt, width, height, seconds, at, ...}
        self.last_id: Optional[str] = None
        self.last_at = 0.0
        self._n = 0

    # ---------------------------------------------------------------- state
    def busy(self) -> bool:
        return self.job is not None

    def have_recent(self) -> bool:
        return self.last_id is not None and time.time() - self.last_at < float(config.IMAGE_FOLLOWUP_S)

    def get(self, iid: str) -> Optional[dict]:
        return self.images.get(iid)

    def payload(self) -> Optional[dict]:
        """Current job, for a client that (re)connects mid-paint."""
        j = self.job
        return None if j is None else {"type": "image_progress", **self._public(j)}

    def _public(self, j: dict) -> dict:
        d = {k: j.get(k) for k in ("id", "kind", "request", "stage", "step", "steps", "elapsed", "source_id", "width", "height")}
        d["since"] = round(time.time() - j["t0"], 1)
        return d

    def _new_id(self) -> str:
        self._n += 1
        return f"{time.strftime('%H%M%S')}-{self._n}"

    def _client(self) -> ComfyClient:
        url = (config.COMFY_URL or "").rstrip("/")
        if url and self.comfy.url != url:
            old = self.comfy
            self.comfy = ComfyClient(url)
            asyncio.get_running_loop().create_task(self._retire(old))
        return self.comfy

    async def _retire(self, old: ComfyClient) -> None:
        """O4 #27: a URL change used to leave the ComfyUI ORA had launched running (VRAM held)."""
        try:
            await asyncio.get_running_loop().run_in_executor(None, old.stop_if_ours)
        except Exception as exc:
            log.warning("ComfyUI: stopping the old instance failed: %s", exc)
        await old.aclose()

    async def broadcast(self, obj: dict) -> None:
        for s in list(getattr(self.e, "sessions", {}).values()):
            await s.send_json(obj)

    # ---------------------------------------------------------------- uploads
    def register_upload(self, data: bytes, name: str = "") -> dict:
        if not data:
            raise ValueError("empty upload")
        if len(data) > int(config.IMAGE_DROP_MAX_MB) * 1024 * 1024:
            raise ValueError(f"image is over {config.IMAGE_DROP_MAX_MB} MB")
        ext = sniff(data)
        if not ext:
            raise ValueError("not an image ORA can read (PNG, JPEG, WebP, GIF or BMP)")
        iid = "d" + self._new_id()
        d = config.ROOT / DROP_DIR_NAME / "dropped"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"dropped-{time.strftime('%Y%m%d-%H%M%S')}-{self._n}{ext}"
        f.write_bytes(data)
        rec = {"id": iid, "kind": "upload", "file": str(f), "name": (name or f.name)[:120], "at": time.time()}
        self.images[iid] = rec
        self.last_id, self.last_at = iid, time.time()
        log.info("image dropped into Talk: %s (%.0f KB) -> %s", rec["name"], len(data) / 1024, f)
        return rec

    # ---------------------------------------------------------------- jobs
    def check(self, intent: G.Intent) -> Optional[str]:
        """None if the job can start, else the line ORA should say instead."""
        if self.job is not None:
            return "I'm still painting the last one."
        if intent.kind == "edit" and self.last_id is None:
            return "I don't have a picture to change yet. Ask me to make one, or drop one into the chat."
        return None

    def start(self, session, intent: G.Intent, *, ready: Optional[Callable[[], Any]] = None,
              done: Optional[Callable[[dict], Any]] = None) -> dict:
        src = self.images.get(self.last_id) if intent.kind == "edit" and self.last_id else None
        job = {"id": self._new_id(), "kind": intent.kind, "request": intent.what, "stage": "queued",
               "step": 0, "steps": int(config.IMAGE_STEPS), "elapsed": None, "t0": time.time(),
               "source_id": src["id"] if src else None, "session": session, "cancelled": False,
               "width": None, "height": None}
        if intent.kind == "t2i":
            job["width"], job["height"] = G.size_for(intent.aspect)      # the card reserves the right shape
        self.job = job
        job["task"] = asyncio.get_running_loop().create_task(self._run(job, intent, src, ready, done),
                                                            name=f"ora-image-{job['id']}")
        log.info("image job %s started: %s %r%s", job["id"], intent.kind, intent.what[:120],
                 f" (source {src['id']})" if src else "")
        return job

    async def _run(self, job: dict, intent: G.Intent, src: Optional[dict], ready, done) -> None:
        res: dict = {"ok": False, "error": "not run", "kind": intent.kind, "request": intent.what}
        try:
            await self.broadcast({"type": "image_progress", **self._public(job)})
            kw: dict = {}
            if src is not None:
                if src["kind"] == "upload":
                    kw["source_file"] = Path(src["file"])
                else:
                    kw["source"] = G.source_ref(src["ref"])
            res = await G.paint(intent, llm=self.e.llm, tts=self.e.tts, comfy=self._client(), ready=ready,
                                on_status=lambda ev: self._status(job, ev), **kw)
        except asyncio.CancelledError:                  # cancelled before paint() got going
            res.update(cancelled=True, error="cancelled")
        except Exception as exc:                        # paint() catches its own; belt and braces
            log.exception("image job %s crashed", job["id"])
            res.update(error=f"{type(exc).__name__}: {exc}")
        if job["cancelled"] and not res.get("ok"):
            res["cancelled"] = True
        res["id"] = job["id"]
        if res.get("ok"):
            self.images[job["id"]] = {
                "id": job["id"], "kind": intent.kind, "file": res["file"], "ref": res["ref"], "request": intent.what,
                "prompt": res.get("prompt", ""), "width": res.get("width"), "height": res.get("height"),
                "seconds": res.get("seconds"), "seed": res.get("seed"), "source_id": job["source_id"], "at": time.time()}
            self.last_id, self.last_at = job["id"], time.time()
        self.job = None
        await self.broadcast(self.done_payload(res))
        if done is not None:
            try:
                r = done(res)
                if asyncio.iscoroutine(r):
                    await r
            except Exception:
                log.exception("image job %s: after-paint handler failed", job["id"])

    def done_payload(self, res: dict) -> dict:
        if res.get("ok"):
            rec = self.images[res["id"]]
            return {"type": "image_done", "id": rec["id"], "kind": rec["kind"], "url": f"/api/image/{rec['id']}",
                    "file": rec["file"], "request": rec["request"], "prompt": rec["prompt"], "width": rec["width"],
                    "height": rec["height"], "seconds": rec["seconds"], "seed": rec["seed"], "source_id": rec["source_id"]}
        return {"type": "image_failed", "id": res.get("id"), "cancelled": bool(res.get("cancelled")),
                "error": res.get("error", "failed"), "seconds": res.get("seconds")}

    async def _status(self, job: dict, ev: dict) -> None:
        st = ev.get("stage")
        if st in ("done", "failed", "cancelled"):
            return                                      # _run sends the final message
        job["stage"] = st
        if "step" in ev:
            job["step"] = ev["step"]
        if ev.get("steps"):
            job["steps"] = ev["steps"]
        if "elapsed" in ev:
            job["elapsed"] = ev["elapsed"]
        await self.broadcast({"type": "image_progress", **self._public(job)})

    async def cancel(self, why: str = "") -> bool:
        j = self.job
        if j is None or j["cancelled"] or j["stage"] not in CANCELLABLE:
            return False
        j["cancelled"] = True
        log.info("image job %s: cancel (%s) at stage %s", j["id"], why or "?", j["stage"])
        if j["stage"] == "painting":
            await self.comfy.interrupt()               # stop the sampler in ComfyUI, not just ORA's wait
        t = j.get("task")
        if t is not None and not t.done():
            t.cancel()
        return True

    async def close(self) -> None:
        j = self.job
        if j is not None:
            await self.cancel("shutdown")
            t = j.get("task")
            if t is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(t), 40)
                except Exception:
                    pass
        try:
            self.comfy.stop_if_ours()
        except Exception:
            pass
        await self.comfy.aclose()
