"""A18 — Ollama as ORA's brain.

R0: find Ollama and start it when nothing answers (ensure_running).
R1: the `Ollama` backend below — native /api/chat translated to the stream events
ORA already uses — and the `Brain` facade in llm.py that picks the backend.

ensure_running() rules (design/A18-ARCHITECTURE.md › Auto-start):
- `GET /api/version` answers → done; an Ollama someone else started (his
  launcher, the tray app, Ollama Tune) is left exactly as it is.
- otherwise find ollama.exe (OLLAMA_EXE → PATH → %LOCALAPPDATA%\\Programs\\Ollama)
  and start `ollama serve` hidden and detached, output → logs/ollama-serve.log,
  with flash attention on, 2 parallel slots and keep-alive forever.
- ORA never stops an Ollama it started.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

from . import config

log = logging.getLogger("ora.ollama")

CREATE_NO_WINDOW = 0x08000000
CREATE_NEW_PROCESS_GROUP = 0x00000200
SERVE_ENV = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_NUM_PARALLEL": "2", "OLLAMA_KEEP_ALIVE": "-1"}

_start_lock = threading.Lock()
_started: dict = {"proc": None}      # the `ollama serve` ORA started this run (never stopped by ORA)


def base_url() -> str:
    return str(getattr(config, "OLLAMA_URL", "http://127.0.0.1:11434") or "http://127.0.0.1:11434").rstrip("/")


def is_local() -> bool:
    host = (urlparse(base_url()).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def version(timeout: float = 1.0, client: Optional[httpx.Client] = None) -> Optional[str]:
    """Ollama's version string, or None when nothing answers."""
    try:
        if client is not None:
            r = client.get(f"{base_url()}/api/version", timeout=timeout)
        else:
            r = httpx.get(f"{base_url()}/api/version", timeout=timeout)
        if r.status_code == 200:
            return str((r.json() or {}).get("version") or "?")
    except Exception:
        pass
    return None


def find_exe() -> Optional[Path]:
    custom = str(getattr(config, "OLLAMA_EXE", "") or "").strip().strip('"')
    if custom:
        p = Path(os.path.expandvars(custom))
        if p.is_file():
            return p
        log.warning("Ollama program path %s doesn't exist — looking in the usual places", p)
    w = shutil.which("ollama")
    if w:
        return Path(w)
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        p = Path(local) / "Programs" / "Ollama" / "ollama.exe"
        if p.is_file():
            return p
    return None


def serve_env() -> dict:
    env = dict(os.environ)
    env.update(SERVE_ENV)
    u = urlparse(base_url())
    if u.port and u.port != 11434:
        env["OLLAMA_HOST"] = f"{u.hostname}:{u.port}"
    return env


def _log_path() -> Path:
    return Path(getattr(config, "ROOT", Path(__file__).resolve().parent.parent)) / "logs" / "ollama-serve.log"


def ensure_running(*, timeout: Optional[float] = None, popen: Callable = subprocess.Popen,
                   sleep: Callable[[float], None] = time.sleep,
                   client: Optional[httpx.Client] = None) -> dict:
    """Make sure Ollama answers. Returns
    {"ok", "running_before", "started", "exe", "ms", "version", "error"}. Never raises."""
    t0 = time.perf_counter()
    res = {"ok": False, "running_before": False, "started": False, "exe": "", "ms": 0.0,
           "version": None, "error": ""}

    def done(**kw) -> dict:
        res.update(kw)
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    v = version(1.0, client)
    if v:
        return done(ok=True, running_before=True, version=v)
    with _start_lock:
        v = version(1.0, client)                     # another caller may have started it while we waited
        if v:
            return done(ok=True, running_before=True, version=v)
        if not getattr(config, "OLLAMA_AUTOSTART", True):
            return done(error="Ollama isn't running and starting it is switched off")
        if not is_local():
            return done(error=f"Ollama at {base_url()} isn't answering (not this PC, so ORA can't start it)")
        exe = find_exe()
        if exe is None:
            return done(error="ORA couldn't find ollama.exe — install Ollama or set its program path")
        res["exe"] = str(exe)
        lp = _log_path()
        try:
            lp.parent.mkdir(parents=True, exist_ok=True)
            out = open(lp, "ab")
            out.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} ORA started: {exe} serve ====\n".encode())
            out.flush()
        except Exception:
            out = subprocess.DEVNULL
        kw: dict = {"stdin": subprocess.DEVNULL, "stdout": out, "stderr": subprocess.STDOUT,
                    "env": serve_env(), "close_fds": True, "cwd": str(exe.parent)}
        if sys.platform == "win32":
            kw["creationflags"] = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        try:
            proc = popen([str(exe), "serve"], **kw)
        except Exception as exc:
            return done(error=f"couldn't start {exe.name}: {str(exc)[:160] or type(exc).__name__}")
        finally:
            if out is not subprocess.DEVNULL:
                try:
                    out.close()                       # the child keeps its own handle
                except Exception:
                    pass
        _started["proc"] = proc
        res["started"] = True
        limit = float(timeout if timeout is not None else getattr(config, "OLLAMA_START_TIMEOUT_S", 20.0))
        deadline = time.perf_counter() + limit
        while time.perf_counter() < deadline:
            v = version(1.0, client)
            if v:
                log.info("ollama: started %s serve — answering after %.0f ms (v%s)", exe, (time.perf_counter() - t0) * 1000, v)
                return done(ok=True, version=v)
            code = proc.poll() if hasattr(proc, "poll") else None
            if code is not None:
                return done(error=f"ollama serve exited (code {code}) — see logs/ollama-serve.log")
            sleep(0.25)
        return done(error=f"started ollama serve but it didn't answer within {limit:.0f} s — see logs/ollama-serve.log")


def quick_status(timeout: float = 1.5, client: Optional[httpx.Client] = None) -> dict:
    """A18 R2: a synchronous look for run.bat's launch check and setup's preflight —
    never starts anything. → {"ok", "version", "models", "loaded", "want", "work", "error"}."""
    out = {"ok": False, "version": None, "models": [], "loaded": [], "want": "", "work": "", "error": ""}
    get = (client.get if client is not None else httpx.get)
    v = version(timeout, client)
    if not v:
        out["error"] = f"not answering at {base_url()}"
        return out
    out.update(ok=True, version=v)
    try:
        r = get(f"{base_url()}/api/tags", timeout=timeout)
        out["models"] = [str(m.get("name") or m.get("model") or "") for m in (r.json().get("models") or [])]
        r = get(f"{base_url()}/api/ps", timeout=timeout)
        out["loaded"] = [str(m.get("name") or m.get("model") or "") for m in (r.json().get("models") or [])]
    except Exception as exc:
        out["error"] = str(exc)[:120] or type(exc).__name__
    want = str(getattr(config, "OLLAMA_MODEL", "") or "")
    if not want:
        for pat in getattr(config, "OLLAMA_PREFER", ()) or ():
            want = next((m for m in out["models"] if pat.lower() in m.lower()), "")
            if want:
                break
    out["want"] = want
    w = str(getattr(config, "OLLAMA_WORK_MODEL", "") or "").lower()
    out["work"] = next((m for m in out["models"] if m.lower() == w), "") or \
        next((m for m in out["models"] if w and w in m.lower()), "")
    return out


def status_lines(st: dict) -> list[tuple[str, str]]:
    """quick_status() → [(level, text)] for the console checks ("ok" | "warn")."""
    if not st.get("ok"):
        how = "ORA starts it at launch" if getattr(config, "OLLAMA_AUTOSTART", True) else \
            "start Ollama (auto-start is off in Tune › Advanced)"
        return [("warn", f"Ollama {st.get('error') or 'not answering'} — {how}")]
    lines = [("ok", f"Ollama v{st.get('version')}: {len(st.get('models') or [])} model(s) pulled"
                    + (f", loaded {', '.join(st['loaded'])}" if st.get("loaded") else ""))]
    pref = list(getattr(config, "OLLAMA_PREFER", ()) or ())
    if not st.get("want"):
        lines.append(("warn", f"no live brain pulled — in a terminal: ollama pull {pref[0] if pref else 'qwen3.5:9b'}"))
    elif st.get("models") and st["want"] not in st["models"] and f"{st['want']}:latest" not in st["models"]:
        lines.append(("warn", NOT_PULLED_TXT.format(m=st["want"])))
    else:
        lines.append(("ok", f"live brain {st['want']}" + (" (loaded)" if st["want"] in (st.get("loaded") or []) else
                                                        " — ORA loads it at launch")))
    wm = str(getattr(config, "OLLAMA_WORK_MODEL", "") or "")
    if wm and not st.get("work"):
        lines.append(("warn", f"work mode model {wm} not pulled — in a terminal: ollama pull {wm}"))
    return lines


NOT_PULLED_TXT = "Ollama doesn't have {m} — in a terminal: ollama pull {m}"


# ================================================================ R1 backend ====
# Same public surface as llm.LmStudio, so the Brain facade can forward any call to
# either. Talks Ollama's native API (design/A18-ARCHITECTURE.md › Ollama backend):
# /api/chat takes think:false, keep_alive and num_ctx per request; /v1 doesn't.
from .llm import BrainDown, LmStudio, ThinkFilter, strip_think   # noqa: E402  (llm imports this module lazily)

NOT_PULLED = NOT_PULLED_TXT


def _b64(url) -> str:
    """data:image/jpeg;base64,XXXX → XXXX (Ollama wants bare base64)."""
    u = str(url or "")
    return u.split("base64,", 1)[1] if "base64," in u else u


def to_native(messages: list[dict]) -> list[dict]:
    """OpenAI-style messages → Ollama /api/chat messages: content parts become
    `content` text + `images` (A12 frames); assistant tool_call arguments become objects."""
    out = []
    for m in messages or []:
        n: dict = {"role": m.get("role", "user")}
        c = m.get("content")
        imgs = list(m.get("images") or [])
        if isinstance(c, list):
            texts = []
            for b in c:
                if not isinstance(b, dict):
                    continue
                t = b.get("type")
                if t == "text":
                    texts.append(str(b.get("text", "")))
                elif t == "image_url":
                    u = b.get("image_url")
                    imgs.append(_b64(u.get("url") if isinstance(u, dict) else u))
            n["content"] = "\n".join(x for x in texts if x)
        else:
            n["content"] = "" if c is None else str(c)
        if imgs:
            n["images"] = imgs
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = (tc or {}).get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {"_raw": args}
            calls.append({"function": {"name": fn.get("name", ""), "arguments": args or {}}})
        if calls:
            n["tool_calls"] = calls
        if n["role"] == "tool" and m.get("name"):
            n["tool_name"] = m["name"]
        out.append(n)
    return out


def _params_b(ps) -> Optional[float]:
    """Ollama's parameter_size ("9.7B", "35.1B", "567M") → billions."""
    import re as _re
    m = _re.match(r"\s*([\d.]+)\s*([BMK]?)", str(ps or ""), _re.I)
    if not m:
        return None
    v = float(m.group(1))
    u = m.group(2).upper()
    return round(v / 1000.0, 3) if u == "M" else (round(v / 1e6, 6) if u == "K" else v)


def to_format(response_format: Optional[dict]):
    """OpenAI response_format → Ollama `format` (a JSON schema, or "json")."""
    if not response_format:
        return None
    t = response_format.get("type")
    if t == "json_schema":
        return ((response_format.get("json_schema") or {}).get("schema")) or "json"
    if t == "json_object":
        return "json"
    return None


class Ollama(LmStudio):
    """ORA's brain on Ollama. Inherits only the size/fit rules and the client
    lifecycle from LmStudio; every request method is Ollama's own."""
    name = "Ollama"
    key = "ollama"

    def __init__(self, *, transport=None, ensure_fn: Optional[Callable[[], dict]] = None):
        super().__init__()
        self._transport = transport             # tests: httpx MockTransport
        self._ensure_fn = ensure_fn or (lambda: ensure_running())
        self._caps: dict[str, list] = {}        # model → /api/show capabilities
        self._maxctx: dict[str, int] = {}       # model → the longest context it supports (/api/show model_info)
        self._ctx: dict[str, int] = {}          # model → num_ctx it was loaded with (a different one reloads it)
        self._loaded: list[str] = []
        self._vram: dict[str, int] = {}
        self._loading: dict[str, asyncio.Task] = {}
        self.parked = False                      # unload_all() emptied it on purpose (painting, switch) — no re-warm
        self.load_count = 0                      # R2: loads done by ORA — the vision pre-warm keys on it
        self.down = ""                           # why ORA thinks Ollama isn't answering ("" = fine)
        self.problem = ""                        # last start failure, shown as a notice
        self.ensure_info: dict = {}
        self.last_usage: dict = {}
        self.version = ""
        self._revive: Optional[asyncio.Task] = None
        self._revive_at = 0.0
        self._rewarm: Optional[asyncio.Task] = None

    # ---- client ---------------------------------------------------------------
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=base_url(), transport=self._transport,
                timeout=httpx.Timeout(connect=3.0, read=float(config.LLM_TIMEOUT_S), write=10.0, pool=5.0),
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120.0),
            )
        return self._client

    def _root(self) -> str:
        return base_url()

    # ---- start / revive -------------------------------------------------------
    async def ensure(self) -> dict:
        """ensure_running() off the event loop; records the outcome."""
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, self._ensure_fn)
        self.ensure_info = res
        if res.get("ok"):
            self.down = self.problem = ""
            self.version = res.get("version") or self.version
        else:
            self.down = res.get("error") or "not answering"
            if self.problem != self.down:
                log.warning("brain: %s", self.down)
            self.problem = self.down
        return res

    def kick_revive(self, why: str = "") -> None:
        """Ollama stopped answering: try to start it again in the background (≤ once per 30 s)."""
        if self._revive is not None and not self._revive.done():
            return
        if time.monotonic() - self._revive_at < 30.0:
            return
        self._revive_at = time.monotonic()
        try:
            self._revive = asyncio.get_running_loop().create_task(self._revive_run(why), name="ora-ollama-revive")
        except RuntimeError:
            pass

    async def _revive_run(self, why: str) -> None:
        log.info("brain: Ollama isn't answering (%s) — checking / starting it", why or "probe")
        res = await self.ensure()
        if res.get("ok"):
            await self.probe(rewarm=False)
            w = await self.warm(why="revived")
            if w.get("ok"):
                log.info("brain: Ollama back (%s) — %s ready", "started by ORA" if res.get("started") else "already running",
                         w.get("model"))

    def _conn_lost(self, exc: Exception) -> BrainDown:
        self.down = f"nothing answers at {base_url()}"
        if getattr(config, "OLLAMA_AUTOSTART", True):
            self.kick_revive(type(exc).__name__)
        return BrainDown(self.down)

    # ---- discovery ------------------------------------------------------------
    async def _ps(self) -> Optional[list[dict]]:
        try:
            r = await self.client().get("/api/ps", timeout=2.5)
            if r.status_code == 200:
                return list(r.json().get("models") or [])
        except Exception:
            pass
        return None

    @staticmethod
    def _nm(m: dict) -> str:
        return str(m.get("name") or m.get("model") or "")

    async def caps(self, model: str) -> list:
        """/api/show capabilities (vision / thinking / tools / completion), cached per model."""
        if not model:
            return []
        if model in self._caps:
            return self._caps[model]
        try:
            r = await self.client().post("/api/show", json={"model": model}, timeout=5.0)
            if r.status_code == 200:
                j = r.json()
                self._caps[model] = list(j.get("capabilities") or [])
                mi = j.get("model_info") or {}
                mx = next((v for k, v in mi.items() if str(k).endswith(".context_length")), 0)
                self._maxctx[model] = int(mx or 0)
                return self._caps[model]
        except Exception:
            pass
        return []

    async def probe(self, *, rewarm: bool = True) -> dict:
        """What Ollama has: downloaded (/api/tags), loaded (/api/ps). Never raises.
        A missing live model is loaded again in the background (A18: never "nothing loaded")."""
        try:
            r = await self.client().get("/api/tags", timeout=2.5)
            r.raise_for_status()
            tags = list(r.json().get("models") or [])
        except Exception as exc:
            if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                self.down = self.down or f"nothing answers at {base_url()}"
                if getattr(config, "OLLAMA_AUTOSTART", True):
                    self.kick_revive("probe")
            return {"ok": False, "backend": self.name, "url": base_url(), "models": [], "loaded": [],
                    "model": self.model(), "error": self.problem or str(exc)[:120] or type(exc).__name__}
        self.down = ""
        names = [self._nm(t) for t in tags if self._nm(t)]
        ps = await self._ps() or []
        loaded = [self._nm(p) for p in ps if self._nm(p)]
        self._vram = {self._nm(p): int(p.get("size_vram") or 0) for p in ps}
        self._loaded = loaded
        self._models = loaded + [m for m in names if m not in loaded]
        self._names = names
        cur = self.model()
        await self.caps(cur)
        warn = self.size_warning(cur) if not self.pin else ""
        if cur and names and cur not in names and f"{cur}:latest" not in names:
            warn = (warn + " " if warn else "") + NOT_PULLED.format(m=cur) + "."
        extra = self.extra_loaded()
        if extra:
            warn = (warn + " " if warn else "") + (
                f"Ollama also has {', '.join(extra)} loaded — it takes VRAM the voice needs.")
        if rewarm and cur and cur in names and cur not in loaded and not self.parked:
            self._kick_rewarm(cur)
        return {"ok": True, "backend": self.name, "url": base_url(), "models": self._models, "loaded": loaded,
                "model": cur, "extra": extra, "warning": warn, "model_type": self.model_type(cur),
                "vram_gb": round(self._vram.get(cur, 0) / 2**30, 2) if cur in self._vram else None,
                "version": self.version or None}

    def _kick_rewarm(self, model: str) -> None:
        if self._rewarm is not None and not self._rewarm.done():
            return
        t = self._loading.get(model)
        if t is not None and not t.done():
            return
        log.info("brain: %s was unloaded — loading it again", model)
        try:
            self._rewarm = asyncio.get_running_loop().create_task(self.warm(model, why="re-warm"), name="ora-ollama-rewarm")
        except RuntimeError:
            pass

    def pick(self, ids: list[str]) -> str:
        """OLLAMA_PREFER over everything downloaded (loading is on request here), then a
        loaded model that fits, then any that fits, then the first."""
        if not ids:
            return ""
        for pat in getattr(config, "OLLAMA_PREFER", ()) or ():
            for m in ids:
                if pat.lower() in m.lower() and self.fits(m):
                    return m
        for m in self._loaded:
            if m in ids and self.fits(m):
                return m
        for m in ids:
            if self.fits(m):
                return m
        return ids[0]

    def model(self) -> str:
        if self.pin:
            return self.pin
        if getattr(config, "OLLAMA_MODEL", ""):
            return str(config.OLLAMA_MODEL)
        return self.pick(self._models) if self._models else ""

    def model_type(self, model: Optional[str] = None) -> str:
        c = self._caps.get(model or self.model())
        if c is None:
            return ""
        return "vlm" if "vision" in c else "llm"

    def extra_loaded(self) -> list[str]:
        cur = self.model()
        return [m for m in self._loaded if m != cur]

    def ctx_for(self, model: str) -> int:
        """num_ctx for `model`: what ORA loaded it with, else WORK_CONTEXT for the work model,
        else OLLAMA_CTX. Every request sends it — a different value makes Ollama reload."""
        if model in self._ctx:
            return int(self._ctx[model])
        if self.pin and model == self.pin:
            return int(config.WORK_CONTEXT)
        return int(getattr(config, "OLLAMA_CTX", 8192))

    def think_for(self, model: str) -> Optional[bool]:
        """think:false/true only for models that can think (others reject the field)."""
        if "thinking" not in self._caps.get(model, []):
            return None
        return bool(getattr(config, "WORK_THINK", False)) if (self.pin and model == self.pin) else False

    def _body(self, model: str, messages: list[dict], *, stream: bool, max_tokens, temperature,
              tools=None, response_format=None) -> dict:
        body = {"model": model, "messages": to_native(messages), "stream": stream, "keep_alive": -1,
                "options": {"num_ctx": self.ctx_for(model),
                            "num_predict": int(max_tokens if max_tokens is not None else config.LLM_MAX_TOKENS),
                            "temperature": float(temperature if temperature is not None else config.LLM_TEMPERATURE)}}
        th = self.think_for(model)
        if th is not None:
            body["think"] = th
        if tools:
            body["tools"] = tools
        fmt = to_format(response_format)
        if fmt is not None:
            body["format"] = fmt
        return body

    async def _ready_model(self) -> str:
        if self.down:
            if getattr(config, "OLLAMA_AUTOSTART", True):
                self.kick_revive("turn")
            raise BrainDown(self.down)
        model = self.model()
        if not model:
            await self.probe(rewarm=False)
            model = self.model()
            if not model:
                if self.down:
                    raise BrainDown(self.down)
                raise RuntimeError("Ollama has no models — in a terminal: ollama pull qwen3.5:9b")
        if model not in self._caps:
            await self.caps(model)
        t = self._loading.get(model)
        if t is not None and not t.done():          # a load is running: wait on it, not on a second one
            try:
                await asyncio.shield(t)
            except Exception:
                pass
        return model

    def _usage(self, j: dict) -> None:
        u = {"prompt_tok": j.get("prompt_eval_count"), "out_tok": j.get("eval_count"), "tps": None, "load_ms": None}
        if j.get("eval_count") and j.get("eval_duration"):
            u["tps"] = round(j["eval_count"] / (j["eval_duration"] / 1e9), 1)
        if j.get("load_duration"):
            u["load_ms"] = round(j["load_duration"] / 1e6)
        self.last_usage = u
        log.debug("llm ollama: prompt %s tok, %s tok/s, load %s ms", u["prompt_tok"], u["tps"], u["load_ms"])

    # ---- chat -----------------------------------------------------------------
    async def stream_events(self, messages: list[dict], *, tools: Optional[list] = None,
                            max_tokens: Optional[int] = None, temperature: Optional[float] = None,
                            reasoning: bool = False, response_format: Optional[dict] = None,
                            meta: Optional[dict] = None):
        """Same events as LmStudio.stream_events: ("text", d) · ("think", d) when reasoning=True ·
        ("tool_start", name) then ("tool", name, args_json) at the end. Ollama sends a tool call
        whole, so tool_start fires as it arrives. The stream is always read to its end (R0: breaking
        at `done` drops the keep-alive connection and every turn reconnects)."""
        model = await self._ready_model()
        body = self._body(model, messages, stream=True, max_tokens=max_tokens, temperature=temperature,
                          tools=tools, response_format=response_format)
        self.last_used = time.time()
        if meta is not None:
            meta["finish_reason"] = ""
        calls: list[tuple[str, str]] = []
        thinkf = ThinkFilter()
        self.reasoning_chars = 0
        cl = self.client()
        try:
            cl._ora_streams = getattr(cl, "_ora_streams", 0) + 1
        except Exception:
            pass
        try:
            try:
                async with cl.stream("POST", "/api/chat", json=body) as resp:
                    if resp.status_code != 200:
                        text = (await resp.aread()).decode("utf-8", "replace")[:300]
                        if resp.status_code == 404 and "not found" in text.lower():
                            raise RuntimeError(NOT_PULLED.format(m=model))
                        raise RuntimeError(f"Ollama {resp.status_code}: {text}")
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            j = json.loads(line)
                        except ValueError:
                            continue
                        if j.get("error"):
                            raise RuntimeError(f"Ollama: {str(j['error'])[:300]}")
                        m = j.get("message") or {}
                        why = m.get("thinking")
                        if why and isinstance(why, str):
                            self.reasoning_chars += len(why)
                            if reasoning:
                                yield ("think", why)
                        piece = m.get("content")
                        if piece:
                            shown, hidden = thinkf.feed(piece)
                            if hidden:
                                self.reasoning_chars += len(hidden)
                                if reasoning:
                                    yield ("think", hidden)
                            if shown:
                                yield ("text", shown)
                        for tc in m.get("tool_calls") or []:
                            fn = (tc or {}).get("function") or {}
                            name = str(fn.get("name") or "")
                            if not name:
                                continue
                            args = fn.get("arguments")
                            calls.append((name, args if isinstance(args, str) else json.dumps(args or {})))
                            yield ("tool_start", name)
                        if j.get("done"):
                            if meta is not None:
                                meta["finish_reason"] = "tool_calls" if calls else str(j.get("done_reason") or "stop")
                            self._usage(j)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                raise self._conn_lost(exc) from exc
        finally:
            try:
                cl._ora_streams -= 1
            except Exception:
                pass
        rest = thinkf.flush()
        if rest:
            yield ("text", rest)
        for name, args in calls:
            yield ("tool", name, args)

    async def complete(self, messages: list[dict], *, max_tokens: int = 400, temperature: float = 0.6,
                       timeout: float = 60.0, response_format: Optional[dict] = None,
                       meta: Optional[dict] = None) -> str:
        model = await self._ready_model()
        body = self._body(model, messages, stream=False, max_tokens=max_tokens, temperature=temperature,
                          response_format=response_format)
        self.last_used = time.time()
        try:
            r = await self.client().post("/api/chat", json=body, timeout=timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise self._conn_lost(exc) from exc
        if r.status_code != 200:
            if r.status_code == 404 and "not found" in r.text.lower():
                raise RuntimeError(NOT_PULLED.format(m=model))
            raise RuntimeError(f"Ollama {r.status_code}: {r.text[:300]}")
        j = r.json()
        self._usage(j)
        if meta is not None:
            meta["finish_reason"] = str(j.get("done_reason") or "stop")
        return strip_think(((j.get("message") or {}).get("content") or "")).strip()

    # ---- hold / free ----------------------------------------------------------
    async def keep_warm(self, system: str = "") -> Optional[float]:
        """Ollama holds the model (keep_alive -1); this only checks it's still there and
        loads it if something unloaded it. ms, or None when Ollama isn't answering."""
        t0 = time.perf_counter()
        w = await self.warm(why="keep-warm")
        if not w.get("ok"):
            return None
        self.warm_pings += 1
        return (time.perf_counter() - t0) * 1000.0

    async def warm(self, model: Optional[str] = None, *, why: str = "boot") -> dict:
        """Load the live model (or `model`) unless it's already loaded with the right context.
        → {"ok", "model", "ms", "already"} (+ "load_ms" / "error")."""
        t0 = time.perf_counter()
        model = model or self.model()
        if not model:
            return {"ok": False, "model": "", "ms": 0.0, "error": "Ollama has no models — in a terminal: ollama pull qwen3.5:9b"}
        self.parked = False
        ps = await self._ps()
        if ps is None:
            return {"ok": False, "model": model, "ms": 0.0, "error": self.down or f"nothing answers at {base_url()}"}
        want = self.ctx_for(model)
        for p in ps:
            if self._nm(p) != model:
                continue
            have = p.get("context_length") or self._ctx.get(model)     # unknown = someone else loaded it
            if have is not None and int(have) == want:
                self._ctx[model] = want
                return {"ok": True, "model": model, "ms": (time.perf_counter() - t0) * 1000.0, "already": True}
        r = await self.load(model, context_length=want)
        r = dict(r, model=model, already=False)
        if r.get("ok"):
            log.info("brain: %s loaded on Ollama in %.0f ms (ctx %d, %s)", model, r["ms"], want, why)
        else:
            log.warning("brain: couldn't load %s on Ollama (%s): %s", model, why, r.get("error"))
        return r

    async def load(self, model: str, *, context_length: Optional[int] = None, timeout: float = 300.0) -> dict:
        """Load and hold one model (keep_alive -1). Concurrent callers share one load.
        → {"ok", "ms"} (+ "load_ms" / "error")."""
        t = self._loading.get(model)
        if t is None or t.done():
            t = asyncio.ensure_future(self._load(model, context_length, timeout))
            self._loading[model] = t
        return await asyncio.shield(t)

    async def _load(self, model: str, context_length: Optional[int], timeout: float) -> dict:
        t0 = time.time()
        ctx = int(context_length or self.ctx_for(model))
        body = {"model": model, "keep_alive": -1, "options": {"num_ctx": ctx}}
        try:
            r = await self.client().post("/api/generate", json=body, timeout=timeout)
            if r.status_code != 200:
                err = NOT_PULLED.format(m=model) if r.status_code == 404 else f"{r.status_code}: {r.text[:200]}"
                return {"ok": False, "ms": (time.time() - t0) * 1000.0, "error": err}
            j = r.json()
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            self._conn_lost(exc)
            return {"ok": False, "ms": (time.time() - t0) * 1000.0, "error": self.down}
        except Exception as exc:
            return {"ok": False, "ms": (time.time() - t0) * 1000.0, "error": str(exc)[:200] or type(exc).__name__}
        self._ctx[model] = ctx
        self.parked = False
        self.load_count += 1                     # R2: a fresh load = a cold vision encoder (app re-pre-warms)
        if model not in self._loaded:
            self._loaded.append(model)
        res = {"ok": True, "ms": (time.time() - t0) * 1000.0}
        if j.get("load_duration"):
            res["load_ms"] = round(j["load_duration"] / 1e6)
        return res

    async def unload(self, model: str, *, wait_s: float = 10.0) -> bool:
        """keep_alive 0, then wait until /api/ps no longer lists it (VRAM really back)."""
        try:
            await self.client().post("/api/generate", json={"model": model, "keep_alive": 0}, timeout=60.0)
        except Exception as exc:
            log.warning("brain: Ollama unload %s failed: %s", model, str(exc)[:120] or type(exc).__name__)
            return False
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            ps = await self._ps()
            if ps is None or not any(self._nm(p) == model for p in ps):
                break
            await asyncio.sleep(0.25)
        if model in self._loaded:
            self._loaded.remove(model)
        return True

    async def catalog(self) -> Optional[list[dict]]:
        """A18 R2: what the Advisor reads — every pulled chat model with its size, quant,
        family, context it's loaded with and the longest it supports. None = not answering."""
        try:
            r = await self.client().get("/api/tags", timeout=2.5)
            if r.status_code != 200:
                return None
            tags = list(r.json().get("models") or [])
        except Exception:
            return None
        ps = {self._nm(p): p for p in (await self._ps() or [])}
        out = []
        for t in tags:
            nm = self._nm(t)
            d = t.get("details") or {}
            fam = str(d.get("family") or "")
            if not nm or "embed" in nm.lower() or "bert" in fam.lower():
                continue                                       # embedders aren't brains
            caps = await self.caps(nm)
            p = ps.get(nm) or {}
            out.append({"id": nm, "arch": fam, "quant": str(d.get("quantization_level") or ""),
                        "params_b": _params_b(d.get("parameter_size")),
                        "loaded": bool(p), "ctx": int(p.get("context_length") or self._ctx.get(nm) or 0) if p else 0,
                        "max_ctx": self._maxctx.get(nm, 0), "publisher": "",
                        "vision": "vision" in caps, "vram_gb": round(int(p.get("size_vram") or 0) / 2**30, 2) if p else None,
                        "size_gb": round(int(t.get("size") or 0) / 2**30, 2)})
        return out

    async def loaded_instances(self) -> Optional[list[dict]]:
        ps = await self._ps()
        if ps is None:
            return None
        return [{"model": self._nm(p), "instance_id": self._nm(p),
                 "context_length": p.get("context_length") or self._ctx.get(self._nm(p)),
                 "flash_attention": None, "size_vram": p.get("size_vram")} for p in ps if self._nm(p)]

    async def downloaded(self) -> Optional[list[dict]]:
        try:
            r = await self.client().get("/api/tags", timeout=5.0)
            if r.status_code != 200:
                return None
            tags = list(r.json().get("models") or [])
        except Exception:
            return None
        ps = await self._ps() or []
        loaded = {self._nm(p) for p in ps}
        return [{"key": self._nm(t), "loaded": self._nm(t) in loaded} for t in tags if self._nm(t)]

    async def unload_all(self) -> dict:
        """Unload every model Ollama holds (painting, work mode). Same shape as LmStudio's:
        {"ok", "unloaded": [instances for reload()], "ms"}. Nothing is re-warmed until
        load() / reload() / warm() runs again."""
        t0 = time.time()
        inst = await self.loaded_instances()
        if inst is None:
            return {"ok": False, "unloaded": [], "ms": 0.0, "error": self.down or "Ollama isn't answering"}
        self.parked = True
        done = []
        for i in inst:
            if await self.unload(i["model"]):
                done.append(i)
        res = {"ok": len(done) == len(inst), "unloaded": done, "ms": (time.time() - t0) * 1000.0}
        if not res["ok"]:
            res["error"] = "Ollama didn't unload " + ", ".join(i["model"] for i in inst if i not in done)
        return res

    async def unload_live(self) -> dict:
        """Backend switch: free only ORA's own brain (live + work), not whatever else his
        tools loaded into Ollama."""
        t0 = time.time()
        mine = {m for m in (self.model(), self.pin) if m}
        inst = await self.loaded_instances()
        if inst is None:
            return {"ok": True, "unloaded": [], "ms": 0.0, "note": "Ollama wasn't answering"}
        self.parked = True
        done = [i for i in inst if i["model"] in mine and await self.unload(i["model"])]
        return {"ok": True, "unloaded": done, "ms": (time.time() - t0) * 1000.0}

    async def reload(self, instances: list[dict], timeout: float = 180.0) -> dict:
        t0 = time.time()
        err = ""
        for i in instances:
            r = await self.load(i["model"], context_length=i.get("context_length"), timeout=timeout)
            if not r.get("ok"):
                err = f"{i['model']}: {r.get('error')}"
        res = {"ok": not err, "ms": (time.time() - t0) * 1000.0}
        if err:
            res["error"] = err
        return res
