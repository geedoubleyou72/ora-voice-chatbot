"""
The brain: `Brain` (A18) picks the backend — Ollama (ora/ollama.py) or LM Studio
(`LmStudio`, OpenAI-compatible, streaming) — and forwards every call to it.
Also the clause chunker that decides when a piece of the reply is ready to be
spoken, and the text cleanup that keeps markdown, emoji and stage directions
out of the TTS.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import AsyncIterator, Optional

import httpx

from . import config

log = logging.getLogger("ora.llm")


def server_name(llm) -> str:
    """A18: "Ollama" / "LM Studio" for any brain client (Brain, a backend, an old fake)."""
    n = getattr(llm, "name", None)
    try:
        n = n() if callable(n) else n
    except Exception:
        n = None
    return str(n or "LM Studio")


class BrainDown(RuntimeError):
    """A18: the brain's server isn't answering at all (not a slow or bad reply). The turn
    says BRAIN_DOWN_LINE at once instead of waiting on a connection that won't come."""


class LmStudio:
    """One pooled AsyncClient for the life of the process (keep-alive)."""
    name = "LM Studio"
    key = "lmstudio"

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None
        self._model: str = ""
        self._models: list[str] = []
        self._types: dict[str, str] = {}      # A12: model id → "llm" | "vlm" (LM Studio's native list)
        self.last_used = time.time()           # A4 O2: idle clock for the keep-warm ping
        self.warm_pings = 0
        self.pin: str = ""                     # A11 work mode: this model wins over settings and LM Studio's list
        self.reasoning_chars = 0               # A11: reasoning seen in the last stream (thinking model)

    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=config.LLM_BASE_URL,
                headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
                timeout=httpx.Timeout(connect=3.0, read=config.LLM_TIMEOUT_S, write=10.0, pool=5.0),
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120.0),
            )
        return self._client

    def reset_client(self) -> None:
        """O4 #23: a URL / timeout change needs a new client — but closing the old one at
        once killed a reply that was still streaming. New requests get a fresh client; the
        old one closes when its last stream ends (or after 3 minutes)."""
        old, self._client = self._client, None
        if old is None:
            return
        async def close_later():
            t0 = time.time()
            while getattr(old, "_ora_streams", 0) > 0 and time.time() - t0 < 180:
                await asyncio.sleep(0.25)
            try:
                await old.aclose()
            except Exception:
                pass
        try:
            asyncio.get_running_loop().create_task(close_later(), name="ora-llm-old-client")
        except RuntimeError:
            pass

    async def aclose(self) -> None:
        if self._client:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None

    # ---- discovery ---------------------------------------------------------
    _BIG = re.compile(r"(\d{2,3})b", re.I)

    async def probe(self) -> dict:
        """Find out what LM Studio has. Prefers its native /api/v0/models
        (reports which models are actually LOADED) and falls back to the
        OpenAI /v1/models list (which lists every downloaded model, loaded or
        not — picking the first of those was how v2's first run ended up on a
        14B coder nobody had loaded). Never raises."""
        loaded: list[str] = []
        all_ids: list[str] = []
        try:
            root = config.LLM_BASE_URL.rstrip("/")
            root = root[:-3] if root.endswith("/v1") else root
            r = await self.client().get(f"{root}/api/v0/models", timeout=2.5)
            if r.status_code == 200:
                for m in r.json().get("data", []):
                    if m.get("type", "llm") not in ("llm", "vlm"):
                        continue
                    mid = m.get("id", "")
                    if not mid:
                        continue
                    all_ids.append(mid)
                    self._types[mid] = m.get("type", "llm")
                    if m.get("state") == "loaded":
                        loaded.append(mid)
        except Exception:
            pass
        if not all_ids:
            try:
                r = await self.client().get("/models", timeout=2.5)
                r.raise_for_status()
                all_ids = [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]
            except Exception as exc:
                return {"ok": False, "models": [], "loaded": [], "model": self.model(), "error": str(exc)[:120]}
        self._models = (loaded + [m for m in all_ids if m not in loaded]) if loaded else all_ids
        self._loaded = loaded
        cur = self.model()
        warn = self.size_warning(cur)
        extra = self.extra_loaded()
        if extra:
            warn = (warn + " " if warn else "") + (
                f"LM Studio also has {', '.join(extra)} loaded — it takes VRAM the voice needs; eject it in LM Studio.")
        return {"ok": True, "models": self._models, "loaded": loaded, "model": cur, "extra": extra,
                "warning": warn, "model_type": self.model_type(cur)}

    def size_warning(self, model: str) -> str:
        m = self._BIG.search(model or "")
        if m and int(m.group(1)) >= 12:
            return (f"{model} looks like a {m.group(1)}B model — on a 16 GB card that leaves no room "
                    f"for the voice; expect stalls after a few sentences. Use an ~8B Q4.")
        return ""

    def fits(self, model: str) -> bool:
        """O6: a live-brain candidate — not an embedding model, not >= 12B (no room
        beside the voice on a 16 GB card)."""
        return bool(model) and "embed" not in model.lower() and not self.size_warning(model)

    def pick(self, ids: list[str]) -> str:
        """O6: choose the live brain from `ids` (loaded first, else downloaded).
        Order: a model matching LLM_PREFER (approved live brains, in order) → the
        first that fits → ids[0]. 2026-10-10: nothing loaded at boot picked the
        first downloaded model (a 14B coder), LM Studio JIT-loaded it for 24 h, and
        it kept winning after the 9B was loaded beside it."""
        if not ids:
            return ""
        for pat in config.LLM_PREFER:
            for m in ids:
                if pat.lower() in m.lower() and self.fits(m):
                    return m
        for m in ids:
            if self.fits(m):
                return m
        return ids[0]

    def model(self) -> str:
        if self.pin:
            return self.pin
        if config.LLM_MODEL:
            return config.LLM_MODEL
        loaded = getattr(self, "_loaded", [])
        if loaded:
            return self.pick(loaded)
        if self._models:
            return self.pick(self._models)
        return ""

    def model_type(self, model: Optional[str] = None) -> str:
        """A12: "vlm" (takes pictures) | "llm" (text only) | "" (unknown — LM Studio
        answered only on the OpenAI list, which carries no type)."""
        return self._types.get(model or self.model(), "")

    def extra_loaded(self) -> list[str]:
        """O6: other LLMs LM Studio holds in VRAM besides the one ORA uses."""
        cur = self.model()
        return [m for m in getattr(self, "_loaded", []) if m != cur]

    # ---- chat --------------------------------------------------------------
    async def stream_chat(self, messages: list[dict], *, max_tokens: Optional[int] = None,
                          temperature: Optional[float] = None, response_format: Optional[dict] = None,
                          meta: Optional[dict] = None) -> AsyncIterator[str]:
        """Text deltas only (no tools). `meta` (O4 #4) receives finish_reason."""
        async for ev in self.stream_events(messages, max_tokens=max_tokens, temperature=temperature,
                                           response_format=response_format, meta=meta):
            if ev[0] == "text":
                yield ev[1]

    async def stream_events(self, messages: list[dict], *, tools: Optional[list] = None,
                            max_tokens: Optional[int] = None,
                            temperature: Optional[float] = None,
                            reasoning: bool = False, response_format: Optional[dict] = None,
                            meta: Optional[dict] = None) -> AsyncIterator[tuple]:
        """Typed stream (A7): ("text", delta) | ("tool_start", name) as soon as a tool
        call begins | ("tool", name, arguments_json) once its arguments are complete.
        A11: a thinking model's reasoning never reaches "text" — <think>…</think> in the
        content is dropped and reasoning_content deltas are counted (reasoning_chars);
        with reasoning=True they are also yielded as ("think", delta).
        O4 #4: `response_format` is passed to LM Studio (json_schema for episodes); `meta`
        gets {"finish_reason": "stop"|"length"|…} so a cut-off reply can be told apart."""
        model = self.model()
        if not model:
            await self.probe()
            model = self.model()
        body = {
            "model": model or "local-model",
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens if max_tokens is not None else config.LLM_MAX_TOKENS,
            "temperature": temperature if temperature is not None else config.LLM_TEMPERATURE,
        }
        if config.LLM_TTL_S:
            body["ttl"] = int(config.LLM_TTL_S)
        self.last_used = time.time()
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if response_format:
            body["response_format"] = response_format
        if meta is not None:
            meta["finish_reason"] = ""
        calls: dict[int, dict] = {}
        thinkf = ThinkFilter()
        self.reasoning_chars = 0
        cl = self.client()
        try:
            cl._ora_streams = getattr(cl, "_ora_streams", 0) + 1    # O4 #23: reset_client waits for these
        except Exception:
            pass
        try:
            async with cl.stream("POST", "/chat/completions", json=body) as resp:
                if resp.status_code != 200:
                    text = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"LM Studio {resp.status_code}: {text}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except Exception:
                        continue
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    why = delta.get("reasoning_content") or delta.get("reasoning")
                    if why and isinstance(why, str):
                        self.reasoning_chars += len(why)
                        if reasoning:
                            yield ("think", why)
                    piece = delta.get("content")
                    if piece:
                        shown, hidden = thinkf.feed(piece)
                        if hidden:
                            self.reasoning_chars += len(hidden)
                            if reasoning:
                                yield ("think", hidden)
                        if shown:
                            yield ("text", shown)
                    for tc in delta.get("tool_calls") or []:
                        try:
                            idx = int(tc.get("index", 0) or 0)
                        except Exception:
                            idx = 0
                        fn = tc.get("function") or {}
                        c = calls.setdefault(idx, {"name": "", "args": "", "started": False})
                        if fn.get("name"):
                            c["name"] = c["name"] or fn["name"]      # some servers repeat the name every chunk
                        if fn.get("arguments"):
                            c["args"] += fn["arguments"]
                        if c["name"] and not c["started"]:
                            c["started"] = True
                            yield ("tool_start", c["name"])
                    if choices[0].get("finish_reason"):
                        if meta is not None:
                            meta["finish_reason"] = str(choices[0]["finish_reason"])
                        break
        finally:
            try:
                cl._ora_streams -= 1
            except Exception:
                pass
        rest = thinkf.flush()
        if rest:
            yield ("text", rest)
        for idx in sorted(calls):
            c = calls[idx]
            if c["name"]:
                yield ("tool", c["name"], c["args"])


    # ---- one-shot completion (A8 prompt rewrite) ---------------------------
    async def complete(self, messages: list[dict], *, max_tokens: int = 400,
                       temperature: float = 0.6, timeout: float = 60.0,
                       response_format: Optional[dict] = None, meta: Optional[dict] = None) -> str:
        """Non-streamed chat completion. Raises on failure."""
        model = self.model()
        if not model:
            await self.probe()
            model = self.model()
        body = {"model": model or "local-model", "messages": messages, "stream": False,
                "max_tokens": int(max_tokens), "temperature": float(temperature)}
        if response_format:
            body["response_format"] = response_format
        if config.LLM_TTL_S:
            body["ttl"] = int(config.LLM_TTL_S)
        self.last_used = time.time()
        r = await self.client().post("/chat/completions", json=body, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"LM Studio {r.status_code}: {r.text[:300]}")
        choices = r.json().get("choices") or []
        if meta is not None:
            meta["finish_reason"] = str((choices[0].get("finish_reason") if choices else "") or "")
        text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        return strip_think(text).strip()

    # ---- keep-warm (A4 O2) ---------------------------------------------------
    async def keep_warm(self, system: str = "") -> Optional[float]:
        """1-token request so LM Studio's idle timer never unloads the model between
        turns. Returns ms, or None on failure (never raises)."""
        t0 = time.perf_counter()
        try:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "ok"}]
            await self.complete(msgs, max_tokens=1, temperature=0.0, timeout=120.0)
            self.warm_pings += 1
            return (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            log.debug("LLM keep-warm failed: %s", exc)
            return None

    # ---- VRAM hand-off (A8): LM Studio's native v1 API (0.4.0+) -------------
    def _root(self) -> str:
        root = config.LLM_BASE_URL.rstrip("/")
        return root[:-3] if root.endswith("/v1") else root

    async def catalog(self) -> Optional[list[dict]]:
        """A18 R2: every chat model the server has, for the Advisor —
        [{id, arch, quant, loaded, ctx, max_ctx, publisher}] from LM Studio's native list
        (/api/v0/models), or None when that API isn't there."""
        try:
            r = await self.client().get(f"{self._root()}/api/v0/models", timeout=2.5)
            if r.status_code != 200:
                return None
            out = []
            for m in r.json().get("data", []):
                if m.get("type", "llm") not in ("llm", "vlm"):
                    continue
                out.append({"id": m.get("id", ""), "arch": m.get("arch", ""), "quant": m.get("quantization", ""),
                            "loaded": m.get("state") == "loaded", "ctx": m.get("loaded_context_length") or 0,
                            "max_ctx": m.get("max_context_length") or 0, "publisher": m.get("publisher", ""),
                            "vision": m.get("type") == "vlm"})
            return out
        except Exception:
            return None

    async def loaded_instances(self) -> Optional[list[dict]]:
        """[{model, instance_id, context_length, flash_attention}] for every
        loaded LLM, or None when LM Studio has no native v1 API (older than 0.4)."""
        try:
            r = await self.client().get(f"{self._root()}/api/v1/models", timeout=5.0)
        except Exception as exc:
            log.warning("LM Studio v1 API unreachable: %s", exc)
            return None
        if r.status_code != 200:
            return None
        out = []
        for m in r.json().get("models", []):
            if m.get("type", "llm") not in ("llm", "vlm"):
                continue
            for inst in m.get("loaded_instances") or []:
                cfg = inst.get("config") or {}
                out.append({"model": m.get("key", ""), "instance_id": inst.get("id", ""),
                            "context_length": cfg.get("context_length"),
                            "flash_attention": cfg.get("flash_attention")})
        return out

    async def downloaded(self) -> Optional[list[dict]]:
        """A11: [{key, loaded}] for every LLM LM Studio has on disk, or None when
        its native v1 API isn't there."""
        try:
            r = await self.client().get(f"{self._root()}/api/v1/models", timeout=5.0)
        except Exception as exc:
            log.warning("LM Studio v1 API unreachable: %s", exc)
            return None
        if r.status_code != 200:
            return None
        return [{"key": m.get("key", ""), "loaded": bool(m.get("loaded_instances"))}
                for m in r.json().get("models", []) if m.get("type", "llm") in ("llm", "vlm") and m.get("key")]

    async def load(self, model: str, *, context_length: Optional[int] = None,
                   timeout: float = 300.0) -> dict:
        """A11: load one model. Returns {"ok", "ms"} (+ "error")."""
        t0 = time.time()
        body: dict = {"model": model}
        if context_length:
            body["context_length"] = int(context_length)
        try:
            r = await self.client().post(f"{self._root()}/api/v1/models/load", json=body, timeout=timeout)
            if r.status_code != 200:
                return {"ok": False, "ms": (time.time() - t0) * 1000.0, "error": f"{r.status_code}: {r.text[:200]}"}
        except Exception as exc:
            return {"ok": False, "ms": (time.time() - t0) * 1000.0, "error": str(exc)[:200] or type(exc).__name__}
        return {"ok": True, "ms": (time.time() - t0) * 1000.0}

    async def unload_all(self) -> dict:
        """Unload every loaded LLM. Returns {"ok", "unloaded": [...instances], "ms"}
        — keep "unloaded" to hand back to reload()."""
        t0 = time.time()
        inst = await self.loaded_instances()
        if inst is None:
            return {"ok": False, "unloaded": [], "ms": 0.0,
                    "error": "LM Studio has no v1 API (needs 0.4.0 or newer) — model stays loaded"}
        done, err = [], ""
        for i in inst:
            try:
                r = await self.client().post(f"{self._root()}/api/v1/models/unload",
                                             json={"instance_id": i["instance_id"]}, timeout=30.0)
                if r.status_code == 200:
                    done.append(i)
                else:
                    err = f"{r.status_code}: {r.text[:200]}"
            except Exception as exc:
                err = str(exc)[:200]
        res = {"ok": not err, "unloaded": done, "ms": (time.time() - t0) * 1000.0}
        if err:
            res["error"] = err
        return res

    async def reload(self, instances: list[dict], timeout: float = 180.0) -> dict:
        """Load back what unload_all() took away, with the same context length."""
        t0 = time.time()
        err = ""
        for i in instances:
            body = {"model": i["model"]}
            if i.get("context_length"):
                body["context_length"] = int(i["context_length"])
            if i.get("flash_attention") is not None:
                body["flash_attention"] = bool(i["flash_attention"])
            try:
                r = await self.client().post(f"{self._root()}/api/v1/models/load", json=body, timeout=timeout)
                if r.status_code != 200:
                    err = f"{i['model']}: {r.status_code}: {r.text[:200]}"
            except Exception as exc:
                err = f"{i['model']}: {str(exc)[:200] or type(exc).__name__}"     # ReadTimeout has no text
        res = {"ok": not err, "ms": (time.time() - t0) * 1000.0}
        if err:
            res["error"] = err
        return res


    # ---- A18 backend switch ------------------------------------------------------
    async def unload_live(self) -> dict:
        """Switching away from LM Studio frees every LLM it holds (O6: any of them takes
        the voice's VRAM)."""
        return await self.unload_all()

    async def warm(self, model: Optional[str] = None, *, why: str = "switch") -> dict:
        """Switching to LM Studio: nothing loaded → load the model it would pick. LM Studio
        boot behaviour is unchanged (probe only, JIT load on the first turn)."""
        t0 = time.time()
        st = await self.probe()
        if not st.get("ok"):
            return {"ok": False, "model": "", "ms": 0.0, "error": st.get("error") or "LM Studio isn't answering"}
        if st.get("loaded"):
            return {"ok": True, "model": st.get("model", ""), "ms": (time.time() - t0) * 1000.0, "already": True}
        found = await self.downloaded() or []
        key = model or config.LLM_MODEL or self.pick([m["key"] for m in found])
        if not key:
            return {"ok": False, "model": "", "ms": 0.0, "error": "LM Studio has no chat model downloaded"}
        r = await self.load(key)
        await self.probe()
        return dict(r, model=key, already=False)


class Brain:
    """A18: `engines.llm`. Holds both backends and forwards every call to the one
    serving (config.LLM_BACKEND: "ollama" | "lmstudio"). Callers don't change.
    Switching (Tune › Brain › Backend) frees the old brain first, then starts / warms
    the new one — no restart."""
    KEYS = ("ollama", "lmstudio")

    def __init__(self, lmstudio=None, ollama=None):
        if ollama is None:
            from .ollama import Ollama
            ollama = Ollama()
        self.backends = {"lmstudio": lmstudio if lmstudio is not None else LmStudio(), "ollama": ollama}
        self.serving = self.wanted()
        self.switching = ""
        self.boot: dict = {}

    @staticmethod
    def wanted() -> str:
        b = str(getattr(config, "LLM_BACKEND", "ollama") or "ollama").lower().replace(" ", "")
        return b if b in Brain.KEYS else "ollama"

    @property
    def active(self):
        return self.backends[self.serving]

    def name(self, key: Optional[str] = None) -> str:
        return self.backends[key or self.serving].name

    def __getattr__(self, attr):
        if attr in ("backends", "serving") or attr.startswith("__"):
            raise AttributeError(attr)
        return getattr(self.active, attr)

    @property
    def pin(self) -> str:
        return self.active.pin

    @pin.setter
    def pin(self, v: str) -> None:
        self.active.pin = v

    @property
    def problem(self) -> str:
        """Why the brain can't run right now ("" = fine) — a notice for every new tab."""
        return str(getattr(self.active, "problem", "") or "")

    async def probe(self) -> dict:
        st = await self.active.probe()
        st.setdefault("backend", self.name())
        st["backend_key"] = self.serving
        if self.switching:
            st["switching"] = self.name(self.switching)
        if self.serving == "lmstudio":
            st.setdefault("url", self.active._root())
        return st

    async def start(self, why: str = "boot") -> dict:
        """Boot / switch: Ollama → make sure it runs (start it if not), probe, load the live
        model so the first turn never waits on a cold load. LM Studio → probe (unchanged at
        boot; a switch to it also loads its model). → {"backend", "ensure", "probe", "warm"}."""
        be = self.active
        out: dict = {"backend": self.serving, "ensure": None, "probe": None, "warm": None}
        if self.serving == "ollama":
            out["ensure"] = await be.ensure()
            out["probe"] = await self.probe() if out["ensure"].get("ok") else {
                "ok": False, "backend": be.name, "models": [], "loaded": [], "model": be.model(),
                "error": out["ensure"].get("error")}
            if out["probe"].get("ok"):
                out["warm"] = await be.warm(why=why)
        else:
            if why != "boot":
                out["warm"] = await be.warm(why=why)
            out["probe"] = await self.probe()
        self.boot = out
        return out

    async def switch(self) -> dict:
        """Serve config.LLM_BACKEND. The old backend's brain is unloaded first (both on the
        GPU at once leaves the voice no room — O6). → {"ok", "from", "to", ...}."""
        to, frm = self.wanted(), self.serving
        if to == frm:
            return {"ok": True, "from": frm, "to": to, "same": True}
        self.switching = to
        t0 = time.time()
        try:
            try:
                un = await self.backends[frm].unload_live()
            except Exception as exc:
                un = {"ok": False, "error": str(exc)[:160] or type(exc).__name__}
            if not un.get("ok"):
                log.warning("brain: couldn't free %s before switching: %s", self.name(frm), un.get("error"))
            self.serving = to
            r = await self.start(why="switch")
            ok = bool((r.get("warm") or {}).get("ok"))
            log.info("brain: switched %s → %s in %.0f ms — %s", self.name(frm), self.name(to), (time.time() - t0) * 1000.0,
                     (r.get("warm") or {}).get("model") or "no model" if ok else
                     (r.get("warm") or r.get("ensure") or r.get("probe") or {}).get("error") or "not ready")
            return {"ok": ok, "from": frm, "to": to, "unloaded": [i.get("model") for i in un.get("unloaded", [])],
                    "ms": (time.time() - t0) * 1000.0, **r}
        finally:
            self.switching = ""

    def reset_client(self) -> None:
        for b in self.backends.values():
            b.reset_client()

    async def aclose(self) -> None:
        for b in self.backends.values():
            await b.aclose()


# ============================================================ thinking (A11) ====
_THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)


def strip_think(text: str) -> str:
    """Drop <think>…</think> (or an unterminated <think>… tail) from a whole reply."""
    return _THINK_BLOCK.sub("", text or "")


class ThinkFilter:
    """Streaming version of strip_think: feed() content deltas, get back
    (shown, hidden). A tag split across deltas is held until it is whole."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.inside = False
        self.buf = ""

    def feed(self, delta: str) -> tuple[str, str]:
        self.buf += delta
        shown, hidden = "", ""
        while self.buf:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.lower().find(tag)
            if i >= 0:
                if self.inside:
                    hidden += self.buf[:i]
                else:
                    shown += self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            keep = self._partial(self.buf, tag)          # a tag may be arriving in pieces
            out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
            if self.inside:
                hidden += out
            else:
                shown += out
            break
        return shown, hidden

    def flush(self) -> str:
        rest, self.buf = self.buf, ""
        return "" if self.inside else rest

    @staticmethod
    def _partial(buf: str, tag: str) -> int:
        low = buf.lower()
        for n in range(min(len(tag) - 1, len(buf)), 0, -1):
            if low.endswith(tag[:n]):
                return n
        return 0


# ============================================================ speech text ====
_MD = [
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s{0,3}[-*+]\s+", re.M), ""),
    (re.compile(r"^\s{0,3}\d+[.)]\s+", re.M), ""),
    (re.compile(r"^\s{0,3}>\s?", re.M), ""),
    (re.compile(r"(\*\*|__|\*|_|~~)"), ""),
]
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF←-⇿⬀-⯿️]",
    flags=re.UNICODE,
)
# Chatterbox Turbo's paralinguistic tags — the only bracketed things allowed
# through, and only when the Turbo engine is active.
PARALINGUISTIC = {"laugh", "chuckle", "cough", "sigh", "gasp", "sniff", "groan", "clear throat"}
_BRACKET = re.compile(r"\[([^\[\]]{1,24})\]|\{([^{}]{1,24})\}|\*([^*\n]{1,40})\*|<([^<>]{1,24})>")
_URL = re.compile(r"https?://\S+|www\.\S+")


def clean_for_speech(text: str, *, allow_tags: bool = False) -> str:
    for pat, repl in _MD:
        text = pat.sub(repl, text)
    text = _URL.sub(" a link ", text)

    def _tag(m: re.Match) -> str:
        inner = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip().lower()
        if allow_tags and m.group(1) is not None and inner in PARALINGUISTIC:
            return f"[{inner}]"
        return " "
    text = _BRACKET.sub(_tag, text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text.strip()


# ============================================================ chunking =======
_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g",
    "i.e", "approx", "inc", "ltd", "co", "no", "fig", "al", "u.s", "a.m", "p.m",
}
_SENT_END = ".!?"
_CLAUSE_END = ",;:—–"


def _ends_sentence(buf: str, i: int) -> bool:
    """Is buf[i] (one of .!?) a real sentence end?"""
    ch = buf[i]
    nxt = buf[i + 1] if i + 1 < len(buf) else " "
    if nxt not in " \n\t\"')”’":
        return False    # 3.5, e.g., etc. mid-token
    if ch == ".":
        j = i - 1
        while j >= 0 and (buf[j].isalnum() or buf[j] == "."):
            j -= 1
        word = buf[j + 1:i].lower()
        if word in _ABBREV or (len(word) == 1 and word.isalpha()):
            return False
        if word.replace(".", "").isdigit() and nxt.isdigit():
            return False
    return True


class ClauseChunker:
    """Feed streamed deltas; get back clauses that are ready for TTS.

    The first clause is cut aggressively (it is the only one anybody waits
    for); later clauses are allowed to grow to sentence length, since they
    render while the previous one plays.
    """

    def __init__(self):
        self.buf = ""
        self.emitted = 0

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            piece = self._cut()
            if piece is None:
                break
            out.append(piece)
        return out

    def flush(self) -> Optional[str]:
        rest = self.buf.strip()
        self.buf = ""
        if rest:
            self.emitted += 1
            return rest
        return None

    def _cut(self) -> Optional[str]:
        buf = self.buf
        first = self.emitted == 0
        # graduated growth: clause n is capped at FIRST_MAX * 2**n, so each clause
        # renders in less time than the one before it takes to play — a long
        # second sentence can no longer starve playback and punch a gap in it.
        grow = min(config.MAX_CHUNK_CHARS, config.FIRST_CHUNK_MAX_CHARS * (2 ** min(self.emitted, 4)))
        min_chars = config.FIRST_CHUNK_MIN_CHARS if first else min(config.LATER_CHUNK_MIN_CHARS, grow // 2)
        soft_max = config.FIRST_CHUNK_MAX_CHARS if first else grow
        hard_max = config.MAX_CHUNK_CHARS if first else max(grow, min_chars + 20)

        # newline always ends a clause
        nl = buf.find("\n")
        if nl >= 0 and buf[:nl].strip():
            return self._take(nl + 1)
        if nl == 0:
            self.buf = buf[1:]
            return self._cut() if self.buf else None

        stripped = len(buf.lstrip())
        if stripped < min_chars:
            return None

        # scan for the earliest acceptable boundary at/after min_chars
        for i, ch in enumerate(buf):
            if i + 1 < min_chars:
                continue
            if ch in _SENT_END and _ends_sentence(buf, i):
                # swallow trailing quote/paren and any run of ?! .
                j = i + 1
                while j < len(buf) and buf[j] in "?!.\"')”’":
                    j += 1
                if j < len(buf) and buf[j] in " \n\t":
                    return self._take(j)
                if j == len(buf):
                    return None     # might still be growing ("..." or a quote)
            elif (first or i + 1 >= soft_max // 2) and ch in _CLAUSE_END and i + 1 < len(buf) and buf[i + 1] in " \n\t":
                return self._take(i + 1)

        # no punctuation yet — cut at a space once we're past the soft max
        if stripped >= soft_max:
            sp = buf.rfind(" ", 0, soft_max + 1)
            if sp >= min_chars:
                return self._take(sp)
        if stripped >= hard_max:
            sp = buf.rfind(" ")
            if sp > 0:
                return self._take(sp)
            return self._take(hard_max)
        return None

    def _take(self, n: int) -> Optional[str]:
        piece = self.buf[:n].strip()
        self.buf = self.buf[n:].lstrip(" ")
        if not piece:
            return None
        self.emitted += 1
        return piece
