"""
ComfyUI client for A8 image generation.

Talks to ComfyUI's local HTTP + websocket API: probe, launch headless when it
isn't running, queue an API-format workflow, follow progress, fetch the
result, interrupt, and free its VRAM afterwards. The HTTP layer is injectable
(`http=`) so tests run against an in-memory fake server.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from . import config

log = logging.getLogger("ora.comfy")

COMFY_LOG_MAX = 10 * 1024 * 1024     # O4 #27: rotate comfy.log past 10 MB (one old copy kept)

ProgressFn = Callable[[dict], Awaitable[None] | None]


class ComfyError(RuntimeError):
    pass


# ---------------------------------------------------------------- paths ----
def shared_dir() -> Path:
    return Path(config.COMFY_ROOT) / "ComfyUI-Shared"


def install_dir() -> Path:
    return Path(config.COMFY_ROOT) / "ComfyUI-Installs" / config.COMFY_INSTANCE / "ComfyUI"


def output_path(ref: dict) -> Path:
    """Absolute path of an output image ref {filename, subfolder, type}."""
    base = shared_dir() / ("output" if ref.get("type", "output") == "output" else ref.get("type", "output"))
    return base / (ref.get("subfolder") or "") / ref["filename"]


def write_model_paths_yaml(dest: Path) -> Path:
    """Point a headless ComfyUI at Desktop's shared model folders — the same
    search paths ComfyUI Desktop adds (seen in its log), one key per folder."""
    models = shared_dir() / "models"
    names = sorted(p.name for p in models.iterdir() if p.is_dir()) if models.is_dir() else []
    lines = ["ora_shared:", f"    base_path: {models}"]
    for n in names:
        lines.append(f"    {n}: {n}")
    if "controlnet" in names and "t2i_adapter" in names:
        lines = [l for l in lines if not l.strip().startswith("controlnet:")]
        lines.append("    controlnet: |\n        controlnet\n        t2i_adapter")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def launch_command(port: int) -> tuple[list[str], Path]:
    inst = install_dir()
    py = inst / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    yaml_path = write_model_paths_yaml(config.ROOT / "logs" / "cache" / "comfy_extra_model_paths.yaml")
    cmd = [str(py), "main.py", "--listen", "127.0.0.1", "--port", str(port),
           "--extra-model-paths-config", str(yaml_path),
           "--output-directory", str(shared_dir() / "output"),
           "--input-directory", str(shared_dir() / "input"),
           "--disable-auto-launch"]
    return cmd, inst


# ------------------------------------------------------------ ws events ----
def ws_event(msg: dict, prompt_id: str) -> Optional[dict]:
    """Turn one ComfyUI websocket message into ORA's view of our job, or None
    when it's about someone else's job / not interesting."""
    t, d = msg.get("type"), msg.get("data") or {}
    pid = d.get("prompt_id")
    if pid is not None and pid != prompt_id:
        return None
    if t == "progress":
        mx = max(1, int(d.get("max") or 1))
        return {"kind": "progress", "step": int(d.get("value") or 0), "steps": mx, "node": d.get("node")}
    if t == "executing":
        if d.get("node") is None and pid == prompt_id:
            return {"kind": "done"}
        return {"kind": "node", "node": d.get("node")}
    if t == "execution_success":
        return {"kind": "done"}
    if t == "execution_error":
        return {"kind": "error", "error": f"{d.get('node_type', '?')}: {d.get('exception_message', 'failed')}".strip()}
    if t == "execution_interrupted":
        return {"kind": "interrupted"}
    if t == "execution_cached":
        return {"kind": "cached", "nodes": d.get("nodes") or []}
    return None


def node_errors_text(body: Any) -> str:
    """Readable summary of a /prompt validation failure."""
    try:
        err = body.get("error") or {}
        parts = [err.get("message", "")]
        for nid, ne in (body.get("node_errors") or {}).items():
            for e in ne.get("errors", [])[:2]:
                parts.append(f"node {nid} {ne.get('class_type', '')}: {e.get('message', '')} {e.get('details', '')}".strip())
        return " | ".join(p for p in parts if p)[:500] or str(body)[:300]
    except Exception:
        return str(body)[:300]


# --------------------------------------------------------------- client ----
class ComfyClient:
    def __init__(self, url: Optional[str] = None, http=None):
        self.url = (url or config.COMFY_URL).rstrip("/")
        self._http = http
        self.proc: Optional[subprocess.Popen] = None     # set when ORA launched it
        self.client_id = uuid.uuid4().hex
        self._logf = None

    def http(self):
        if self._http is None:
            import httpx
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(connect=2.0, read=60.0, write=60.0, pool=5.0))
        return self._http

    async def aclose(self) -> None:
        if self._http is not None and hasattr(self._http, "aclose"):
            try:
                await self._http.aclose()
            except Exception:
                pass

    # ---- liveness ---------------------------------------------------------
    async def alive(self) -> Optional[dict]:
        try:
            r = await self.http().get(f"{self.url}/system_stats", timeout=2.0)
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    def launch(self) -> None:
        port = int(self.url.rsplit(":", 1)[-1]) if self.url.rsplit(":", 1)[-1].isdigit() else 8188
        cmd, cwd = launch_command(port)
        if not Path(cmd[0]).exists():
            raise ComfyError(f"ComfyUI's Python not found at {cmd[0]} — check COMFY_ROOT / COMFY_INSTANCE")
        logp = config.ROOT / "logs" / "comfy.log"
        # O4 #27: a relaunch (ComfyUI died) leaked the previous handle, and the log grew forever
        if self._logf:
            try:
                self._logf.close()
            except Exception:
                pass
            self._logf = None
        try:
            if logp.exists() and logp.stat().st_size > COMFY_LOG_MAX:
                os.replace(logp, logp.with_suffix(".log.1"))
        except OSError as exc:
            log.debug("comfy.log rotate: %s", exc)
        logp.parent.mkdir(parents=True, exist_ok=True)
        self._logf = open(logp, "ab")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = dict(os.environ)
        for k in ("CUDA_CACHE_PATH", "PYTHONPATH", "PYTHONHOME"):   # ORA's env must not leak into Comfy's Python
            env.pop(k, None)
        self.proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=self._logf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags, env=env)
        log.info("ComfyUI: launched headless (pid %s) — %s", self.proc.pid, " ".join(cmd[1:]))

    async def ensure_running(self, on_status: Optional[Callable[[str], Any]] = None,
                             timeout: Optional[float] = None) -> dict:
        st = await self.alive()
        if st:
            return {"ok": True, "launched": False, "stats": st}
        if not config.COMFY_AUTOSTART:
            raise ComfyError("ComfyUI isn't running — start ComfyUI, or turn on auto-start in Tune › Images")
        if self.proc is None or self.proc.poll() is not None:
            self.launch()
            if on_status:
                r = on_status("starting ComfyUI")
                if asyncio.iscoroutine(r):
                    await r
        t0 = time.time()
        limit = float(timeout or config.COMFY_START_TIMEOUT_S)
        while time.time() - t0 < limit:
            if self.proc is not None and self.proc.poll() is not None:
                raise ComfyError(f"ComfyUI exited during start (code {self.proc.returncode}) — see logs/comfy.log")
            st = await self.alive()
            if st:
                log.info("ComfyUI: up in %.1fs", time.time() - t0)
                return {"ok": True, "launched": True, "stats": st, "start_s": round(time.time() - t0, 1)}
            await asyncio.sleep(1.0)
        raise ComfyError(f"ComfyUI didn't answer within {limit:.0f} s — see logs/comfy.log")

    def stop_if_ours(self) -> None:
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
        if self._logf:
            try:
                self._logf.close()
            except Exception:
                pass
            self._logf = None

    # ---- jobs -------------------------------------------------------------
    async def queue(self, workflow: dict) -> str:
        r = await self.http().post(f"{self.url}/prompt", json={"prompt": workflow, "client_id": self.client_id}, timeout=30.0)
        try:
            body = r.json()
        except Exception:
            body = {"error": {"message": getattr(r, "text", "")[:300]}}
        if r.status_code != 200 or "prompt_id" not in body:
            raise ComfyError(f"ComfyUI rejected the workflow: {node_errors_text(body)}")
        return body["prompt_id"]

    async def history(self, prompt_id: str) -> Optional[dict]:
        r = await self.http().get(f"{self.url}/history/{prompt_id}", timeout=10.0)
        if r.status_code != 200:
            return None
        return (r.json() or {}).get(prompt_id)

    async def run(self, workflow: dict, on_progress: Optional[ProgressFn] = None,
                  timeout: Optional[float] = None) -> dict:
        """Queue and wait. Returns {"prompt_id", "images": [refs], "seconds"}.
        Uses the websocket for live steps when `websockets` is installed,
        polling /history otherwise (and always to read the result)."""
        limit = float(timeout or config.IMAGE_TIMEOUT_S)
        t0 = time.time()
        ws = await self._ws_open()
        try:
            pid = await self.queue(workflow)
            log.info("image queued (prompt %s)", pid)
            if ws is not None:
                await self._follow_ws(ws, pid, on_progress, limit - (time.time() - t0))
            entry = await self._poll_history(pid, on_progress, limit - (time.time() - t0), t0)
        finally:
            if ws is not None:
                try:
                    await ws.close()
                except Exception:
                    pass
        st = entry.get("status") or {}
        if st.get("status_str") == "error":
            msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
            detail = msgs[0][1] if msgs else {}
            raise ComfyError(f"{detail.get('node_type', 'ComfyUI')}: {detail.get('exception_message', 'generation failed')}".strip())
        images = []
        for out in (entry.get("outputs") or {}).values():
            images.extend(out.get("images") or [])
        images = [i for i in images if i.get("type", "output") == "output"] or images
        if not images:
            raise ComfyError("ComfyUI finished but returned no image")
        return {"prompt_id": pid, "images": images, "seconds": round(time.time() - t0, 1)}

    async def _ws_open(self):
        try:
            import websockets
        except Exception:
            return None
        u = self.url.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={self.client_id}"
        try:
            return await asyncio.wait_for(websockets.connect(u, max_size=None), 5.0)
        except Exception as exc:
            log.info("ComfyUI websocket unavailable (%s) — polling for progress", exc)
            return None

    async def _follow_ws(self, ws, pid: str, on_progress, limit: float) -> None:
        end = time.time() + max(1.0, limit)
        while time.time() < end:
            try:
                raw = await asyncio.wait_for(ws.recv(), min(2.0, max(0.5, end - time.time())))
            except asyncio.TimeoutError:
                # quiet socket: never trust it alone — if /history has the job, it's finished
                # (2026-10-07 bench: image saved at 40 s, the wait never ended)
                if await self.history(pid):
                    log.info("image finished (seen in /history; no websocket 'done' event)")
                    return
                continue
            except Exception:
                return                       # socket dropped — history polling takes over
            if isinstance(raw, (bytes, bytearray)):
                continue                     # live preview frames
            try:
                ev = ws_event(json.loads(raw), pid)
            except Exception:
                continue
            if ev is None:
                continue
            if ev["kind"] == "error":
                raise ComfyError(ev["error"])
            if ev["kind"] == "interrupted":
                raise ComfyError("interrupted")
            if on_progress:
                r = on_progress(ev)
                if asyncio.iscoroutine(r):
                    await r
            if ev["kind"] == "done":
                return

    async def _poll_history(self, pid: str, on_progress, limit: float, t0: float) -> dict:
        end = time.time() + max(1.0, limit)
        last = 0.0
        while time.time() < end:
            entry = await self.history(pid)
            if entry:                        # ComfyUI writes history only when the job has finished (ok or error)
                return entry
            if on_progress and time.time() - last >= 2.0:
                last = time.time()
                r = on_progress({"kind": "waiting", "elapsed": round(time.time() - t0, 1)})
                if asyncio.iscoroutine(r):
                    await r
            await asyncio.sleep(0.5)
        raise ComfyError(f"image timed out after {config.IMAGE_TIMEOUT_S} s")

    async def fetch(self, ref: dict) -> bytes:
        r = await self.http().get(f"{self.url}/view", params={"filename": ref["filename"], "subfolder": ref.get("subfolder", ""),
                                                               "type": ref.get("type", "output")}, timeout=30.0)
        if r.status_code != 200:
            raise ComfyError(f"couldn't fetch {ref['filename']} ({r.status_code})")
        return r.content

    async def upload(self, data: bytes, name: str, subfolder: Optional[str] = None) -> str:
        """Put an image into ComfyUI's input folder. Returns the LoadImage name."""
        sub = config.IMAGE_SUBFOLDER if subfolder is None else subfolder
        r = await self.http().post(f"{self.url}/upload/image", files={"image": (name, data, "image/png")},
                                   data={"subfolder": sub, "type": "input", "overwrite": "true"}, timeout=30.0)
        if r.status_code != 200:
            raise ComfyError(f"upload failed ({r.status_code})")
        b = r.json()
        return f"{b['subfolder']}/{b['name']}" if b.get("subfolder") else b["name"]

    async def interrupt(self) -> None:
        try:
            await self.http().post(f"{self.url}/interrupt", json={}, timeout=5.0)
        except Exception as exc:
            log.warning("ComfyUI interrupt failed: %s", exc)

    async def free(self) -> bool:
        """Ask ComfyUI to drop its models from VRAM (it stays running)."""
        try:
            r = await self.http().post(f"{self.url}/free", json={"unload_models": True, "free_memory": True}, timeout=30.0)
            return r.status_code == 200
        except Exception as exc:
            log.warning("ComfyUI free failed: %s", exc)
            return False

    async def vram_free_gb(self) -> Optional[float]:
        st = await self.alive()
        try:
            return round(st["devices"][0]["vram_free"] / 1024 ** 3, 2)
        except Exception:
            return None
