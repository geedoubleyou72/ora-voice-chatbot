"""
The Advisor: reads the machine, reads what the brain's server (Ollama / LM Studio) has loaded, measures the
model, and turns that into settings — applied automatically when auto-tune is
on, always visible and overridable in the Advisor tab.

Flow
  1. resources()      CPU / RAM / GPU / VRAM (psutil optional, torch for VRAM)
  2. model_info()     backend catalog() (A18 R2): id, arch, quant, params, context
  3. quick_bench()    one 24-token streamed request → ttft + tokens/s
  4. profile()        Fits / Tight / Starving + the numbers behind it
  5. recommend()      settings dict + server checklist + model picks
  6. apply()          writes the settings the user has NOT overridden

Override model: settings.json carries `user_overrides` (keys the user set by
hand — auto-tune never touches those until the user hands them back) and
`user_presets` (named bundles the user saved). Every decision is logged with
its reason so the log alone explains why a knob moved.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from typing import Optional

from . import config, settings

log = logging.getLogger("ora.advisor")

AUTO_KEYS = ["max_tokens", "first_chunk_chars", "later_chunk_chars", "prebuffer_ms",
             "history_turns", "memory_prompt_chars", "silence_ms", "stt_device", "stt_compute"]

# rough resident footprints of ORA's own models (GB)
FOOT_TURBO = 1.8
FOOT_CLASSIC = 3.2
FOOT_WHISPER = {"tiny.en": 0.2, "base.en": 0.35, "small.en": 0.9, "medium.en": 2.2}

_PARAMS = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", re.I)
_QUANT = re.compile(r"(q[2-8](?:_k(?:_[sml])?)?|iq[1-4][_a-z]*|f16|fp16|bf16|q8_0|q4_0|q5_0|q6_k|q5_k_m|q4_k_m|q3_k_m)", re.I)
_BITS = {"q2": 2.6, "q3": 3.5, "iq3": 3.4, "q4": 4.6, "iq4": 4.3, "q5": 5.6, "q6": 6.6, "q8": 8.5, "f16": 16, "fp16": 16, "bf16": 16}


def _bits_for(quant: str) -> float:
    q = (quant or "").lower()
    for k, v in _BITS.items():
        if q.startswith(k):
            return v
    return 4.6      # LM Studio's default GGUF pick is usually Q4_K_M


def parse_model(mid: str, arch: str = "", quant: str = "") -> dict:
    m = _PARAMS.search(mid or "")
    params = float(m.group(1)) if m else None
    q = quant or (_QUANT.search(mid or "").group(1) if _QUANT.search(mid or "") else "")
    return {"id": mid, "arch": arch, "quant": q.upper() if q else "", "params_b": params}


def estimate_vram_gb(params_b: Optional[float], quant: str, ctx: int) -> Optional[float]:
    if not params_b:
        return None
    weights = params_b * _bits_for(quant) / 8.0 * 1.06
    kv = (ctx or 4096) / 1000.0 * (0.06 + 0.012 * params_b)
    return round(weights + kv + 0.4, 2)      # +0.4 GB CUDA context / scratch


class Advisor:
    def __init__(self, engines):
        self.e = engines
        self.model: dict = {}
        self.bench: dict = {}
        self.resources: dict = {}
        self.turns: list[dict] = []
        self.profile: dict = {}
        self.recs: dict = {}
        self.last_model_id: str = ""
        self.last_tuned_at: float = 0.0
        self.busy = False
        self.phase: Optional[dict] = None   # D4 step 3: {step, of} while a pass runs (Advisor loading state)
        self._task: Optional[asyncio.Task] = None
        self.listeners: set = set()
        self.on_effects = None             # async (applied: dict, effects: set) -> None, set by app
        self.state = settings.extra()      # user_overrides / user_presets / auto_tune

    # ------------------------------------------------------------ 1. resources
    def resources_sync(self) -> dict:
        out: dict = {"cpu": {}, "ram": {}, "gpu": {}, "ora": {}}
        out["cpu"]["cores"] = os.cpu_count()
        try:
            import psutil
            out["cpu"]["percent"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            out["ram"] = {"total_gb": round(vm.total / 2**30, 1), "free_gb": round(vm.available / 2**30, 1),
                          "percent": vm.percent}
            out["cpu"]["name"] = _cpu_name()
        except Exception:
            out["cpu"]["percent"] = None
            out["ram"] = {"total_gb": None, "free_gb": None, "percent": None}
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info(0)
                out["gpu"] = {"ok": True, "name": torch.cuda.get_device_name(0),
                              "total_gb": round(total / 2**30, 2), "free_gb": round(free / 2**30, 2),
                              "used_gb": round((total - free) / 2**30, 2)}
            else:
                out["gpu"] = {"ok": False}
        except Exception as exc:
            out["gpu"] = {"ok": False, "error": str(exc)[:80]}
        tts = FOOT_TURBO if config.TTS_ENGINE == "turbo" else (FOOT_CLASSIC if config.TTS_ENGINE == "classic" else 0.0)
        stt = FOOT_WHISPER.get(config.WHISPER_MODEL, 0.5) if self.e.stt.device == "cuda" else 0.0
        out["ora"] = {"tts_gb": tts, "stt_gb": stt, "total_gb": round(tts + stt, 2)}
        return out

    async def refresh_resources(self) -> dict:
        loop = asyncio.get_running_loop()
        self.resources = await loop.run_in_executor(None, self.resources_sync)
        return self.resources

    # ------------------------------------------------------------ 2. model info
    def server(self) -> str:
        """A18: "Ollama" / "LM Studio" — whichever runs the brain."""
        n = getattr(getattr(getattr(self, "e", None), "llm", None), "name", None)
        try:
            return str(n() if callable(n) else n or "LM Studio")
        except Exception:
            return "LM Studio"

    async def model_info(self) -> dict:
        """A18 R2: through the serving backend's catalog() (Ollama /api/tags + /api/ps +
        /api/show, LM Studio /api/v0/models) — no direct LM Studio call."""
        info: dict = {"ok": False, "models": []}
        st = await self.e.llm.probe()          # refreshes the loaded/downloaded lists + model()
        cat = None
        try:
            cat = await self.e.llm.catalog()
        except Exception:
            cat = None
        if cat is not None:
            models = []
            for m in cat:
                p = parse_model(m.get("id", ""), m.get("arch", ""), m.get("quant", ""))
                if m.get("params_b"):
                    p["params_b"] = m["params_b"]
                p.update({k: m[k] for k in ("loaded", "ctx", "max_ctx", "publisher", "vision", "vram_gb", "size_gb") if k in m})
                models.append(p)
            info = {"ok": True, "models": models, "native": True}
        if not info["ok"]:
            info = {"ok": st["ok"], "native": False,
                    "models": [dict(parse_model(mid), loaded=(mid in st.get("loaded", [])), ctx=0, max_ctx=0)
                               for mid in st.get("models", [])]}
            if not st.get("ok"):
                info["error"] = st.get("error") or ""
        info["server"] = self.server()
        chosen = self.e.llm.model()
        cur = next((m for m in info["models"] if m["id"] == chosen), None) or (parse_model(chosen) | {"loaded": False, "ctx": 0, "max_ctx": 0} if chosen else {})
        if cur:
            cur["est_vram_gb"] = estimate_vram_gb(cur.get("params_b"), cur.get("quant", ""), cur.get("ctx") or 4096)
        info["current"] = cur
        self.model = info
        return info

    # ------------------------------------------------------------ 3. bench
    async def quick_bench(self) -> dict:
        """One tiny streamed completion. ~1–2 s. Gives ttft + tokens/s."""
        msgs = [{"role": "system", "content": "Reply with exactly twelve short words about the weather."},
                {"role": "user", "content": "Go."}]
        t0 = time.perf_counter()
        ttft = None
        n = 0
        try:
            async for delta in self.e.llm.stream_chat(msgs, max_tokens=24, temperature=0.0):
                n += 1
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
            total = time.perf_counter() - t0
            gen_s = max(0.001, total - (ttft or 0) / 1000.0)
            self.bench = {"ok": n > 0, "ttft_ms": round(ttft or 0), "tok_s": round(n / gen_s, 1) if n > 1 else None,
                          "tokens": n, "at": time.time(), "model": self.e.llm.model()}
        except Exception as exc:
            self.bench = {"ok": False, "error": (str(exc) or type(exc).__name__)[:160], "at": time.time(), "model": self.e.llm.model()}
        log.info("advisor bench: %s", self.bench)
        return self.bench

    # ------------------------------------------------------------ 4. profile
    def observe(self, rec: dict) -> None:
        self.turns.append(rec)
        self.turns = self.turns[-20:]

    def measured(self) -> dict:
        rows = [r for r in self.turns if r.get("source") != "system"][-10:]
        def med(k):
            v = sorted(x[k] for x in rows if isinstance(x.get(k), (int, float)))
            return v[len(v) // 2] if v else None
        return {"n": len(rows), "ttft_ms": med("ttft_ms"), "first_audio_ms": med("first_audio_ms"),
                "rtf": med("rtf"), "vram_free_gb": med("vram_free_gb"), "total_ms": med("total_ms"),
                "rows": rows}

    def compute_profile(self) -> dict:
        g = self.resources.get("gpu", {})
        cur = self.model.get("current") or {}
        free = g.get("free_gb")
        total = g.get("total_gb")
        tok_s = self.bench.get("tok_s")
        meas = self.measured()
        reasons = []
        if not g.get("ok"):
            verdict = "no-gpu"
            reasons.append("No CUDA GPU visible — everything runs on CPU.")
        elif not cur.get("loaded", False) and cur.get("est_vram_gb") and total:
            budget = total - self.resources.get("ora", {}).get("total_gb", 2.3) - 1.5
            verdict = "fits" if cur["est_vram_gb"] <= budget * 0.8 else ("tight" if cur["est_vram_gb"] <= budget else "starving")
            reasons.append(f"{cur['id']} is not loaded yet; estimated need {cur['est_vram_gb']} GB vs {budget:.1f} GB available once ORA's voice and ears are resident.")
        else:
            if free is None:
                verdict = "unknown"
            elif free >= 3.0:
                verdict = "fits"; reasons.append(f"{free} GB VRAM free with everything loaded.")
            elif free >= 1.5:
                verdict = "tight"; reasons.append(f"Only {free} GB VRAM free — long replies will start to page.")
            else:
                verdict = "starving"; reasons.append(f"{free} GB VRAM free — the model is paging; the voice and ears stall behind it.")
        if tok_s is not None:
            if tok_s < 12:
                reasons.append(f"Model decodes at {tok_s} tokens/s — below the ~12 needed to stay ahead of speech.")
                if verdict == "fits":
                    verdict = "tight"
            else:
                reasons.append(f"Model decodes at {tok_s} tokens/s.")
        if meas.get("rtf") and meas["rtf"] > 0.6:
            reasons.append(f"Voice rendering at rtf {meas['rtf']} over the last turns — GPU contention.")
            if verdict == "fits":
                verdict = "tight"
        self.profile = {"verdict": verdict, "reasons": reasons, "free_gb": free, "total_gb": total,
                        "tok_s": tok_s, "ttft_ms": self.bench.get("ttft_ms"), "measured": meas}
        return self.profile

    # ------------------------------------------------------------ 5. recommend
    def recommend(self) -> dict:
        p = self.profile or self.compute_profile()
        v = p["verdict"]
        tok_s = p.get("tok_s") or 20
        cur = self.model.get("current") or {}
        g = self.resources.get("gpu", {})

        if v == "fits" and tok_s >= 25:
            tier, vals = "fast", dict(max_tokens=200, first_chunk_chars=8, later_chunk_chars=60, prebuffer_ms=200,
                                     history_turns=12, memory_prompt_chars=1500, silence_ms=400)
        elif v in ("fits", "tight") and tok_s >= 12:
            tier, vals = "balanced", dict(max_tokens=140, first_chunk_chars=6, later_chunk_chars=50, prebuffer_ms=260,
                                         history_turns=8, memory_prompt_chars=1000, silence_ms=400)
        else:
            tier, vals = "survival", dict(max_tokens=100, first_chunk_chars=6, later_chunk_chars=45, prebuffer_ms=400,
                                         history_turns=6, memory_prompt_chars=600, silence_ms=450)
        why = {
            "max_tokens": "Shorter replies = less decode time the voice has to wait on.",
            "first_chunk_chars": "Earlier first cut = first word sooner.",
            "later_chunk_chars": "Longer later clauses smooth playback once audio is flowing.",
            "prebuffer_ms": "More buffered audio before playback starts covers uneven generation.",
            "history_turns": "Fewer past turns = smaller prompt = faster first token.",
            "memory_prompt_chars": "Less memory text per layer = smaller prompt.",
            "silence_ms": "How long you must pause before ORA answers.",
        }
        # ears on CPU when VRAM is the problem
        if v == "starving" and g.get("ok"):
            vals["stt_device"] = "cpu"; vals["stt_compute"] = "int8"
            why["stt_device"] = "Moves Whisper's ~0.4 GB off the GPU; base.en on CPU is ~150 ms."
            why["stt_compute"] = "int8 is the CPU-native precision."
        elif g.get("ok"):
            vals["stt_device"] = "auto"; vals["stt_compute"] = "float16"
            why["stt_device"] = "GPU Whisper is ~40 ms."
            why["stt_compute"] = "float16 on the GPU."
        meas = p.get("measured", {})
        if meas.get("rtf") and meas["rtf"] > 0.6:
            vals["prebuffer_ms"] = min(900, vals["prebuffer_ms"] + 150)
            vals["later_chunk_chars"] = min(200, vals["later_chunk_chars"] + 20)

        # server-side checklist (we can't set these; we can tell exactly what to click)
        lms = []
        ctx = cur.get("ctx") or 0
        if self.server() == "Ollama":
            # A18: ORA loads the brain itself (keep_alive -1, num_ctx from Tune) — only the
            # server's own start-up settings are left to the person.
            if ctx and ctx > 8192:
                lms.append({"what": f"Context {ctx} → 8192", "where": "ORA › Tune › Brain › Advanced › Context (tokens)",
                            "why": "KV cache for a long context eats the VRAM the voice needs."})
            if v in ("tight", "starving"):
                lms.append({"what": "OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0",
                            "where": "Windows › environment variables (then restart Ollama)",
                            "why": "Lower memory per token. ORA sets flash attention itself only when it starts Ollama."})
            ex = [m["id"] for m in self.model.get("models", []) if m.get("loaded") and m["id"] != cur.get("id")]
            if ex:
                lms.append({"what": f"Unload {', '.join(ex)}", "where": "terminal: " + " ; ".join(f"ollama stop {x}" for x in ex),
                            "why": "Another model held in VRAM leaves the voice no room."})
        else:
            if ctx and ctx > 8192:
                lms.append({"what": f"Context length {ctx} → 4096", "where": "LM Studio › model load settings", "why": "KV cache for a long context eats the VRAM the voice needs."})
            if v in ("tight", "starving"):
                lms.append({"what": "Keep model in memory: ON", "where": "LM Studio › Developer › server settings", "why": "Stops LM Studio unloading and reloading between turns."})
                lms.append({"what": "Flash Attention: ON, GPU offload: all layers", "where": "LM Studio › model load settings", "why": "Lower memory per token, no CPU round-trips."})
        if v == "starving":
            lms.append({"what": "Close other GPU apps (browser video, games, Resolve)", "where": "Windows", "why": "Every GB on the card counts."})

        # model picks
        budget = None
        if g.get("total_gb"):
            budget = round(g["total_gb"] - self.resources.get("ora", {}).get("total_gb", 2.3) - 1.5, 1)
        picks = []
        for m in self.model.get("models", []):
            est = estimate_vram_gb(m.get("params_b"), m.get("quant", ""), 4096)
            fit = "unknown"
            if est is not None and budget is not None:
                fit = "fits" if est <= budget * 0.8 else ("tight" if est <= budget else "no")
            picks.append({"id": m["id"], "params_b": m.get("params_b"), "quant": m.get("quant", ""), "est_gb": est,
                          "fit": fit, "loaded": m.get("loaded", False), "current": m["id"] == cur.get("id")})
        order = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
        picks.sort(key=lambda x: (order[x["fit"]], -(x["params_b"] or 0)))
        suggest = None
        if v == "starving" or (cur.get("params_b") or 0) >= 12:
            suggest = next((x for x in picks if x["fit"] == "fits" and not x["current"] and 3 <= (x["params_b"] or 0) <= 9), None) \
                or next((x for x in picks if x["fit"] == "fits" and not x["current"]), None)

        self.recs = {"tier": tier, "values": vals, "why": why, "lmstudio": lms, "server": self.server(), "picks": picks,
                     "suggest": suggest, "budget_gb": budget, "at": time.time()}
        return self.recs

    # ------------------------------------------------------------ 6. apply
    def apply(self, *, force_keys: Optional[list[str]] = None) -> dict:
        """Apply recommendations to every key the user hasn't overridden
        (or exactly `force_keys`). Returns what changed with reasons."""
        recs = self.recs or self.recommend()
        overrides = set(self.state.get("user_overrides", []))
        keys = force_keys if force_keys is not None else [k for k in recs["values"] if k not in overrides]
        changes = {k: recs["values"][k] for k in keys if k in recs["values"]}
        applied, effects = settings.apply(changes)
        for k, v in applied.items():
            log.info("auto-tune: %s → %s (%s tier: %s)", k, v, recs["tier"], recs["why"].get(k, ""))
        if force_keys is not None:
            # a manual Apply hands those keys back to auto management
            self.state["user_overrides"] = sorted(overrides - set(force_keys))
            settings.save_extra(self.state)
        self.last_tuned_at = time.time()
        self.state["last_autotune"] = {"model": self.e.llm.model(), "tier": recs["tier"], "applied": applied,
                                       "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        settings.save_extra(self.state)
        return {"applied": applied, "effects": sorted(effects), "tier": recs["tier"]}

    # ------------------------------------------------------------ overrides / presets
    def mark_user(self, keys: list[str]) -> None:
        ov = set(self.state.get("user_overrides", []))
        ov |= {k for k in keys if k in AUTO_KEYS}
        self.state["user_overrides"] = sorted(ov)
        settings.save_extra(self.state)

    def release(self, keys: Optional[list[str]] = None) -> None:
        ov = set(self.state.get("user_overrides", []))
        ov = set() if keys is None else ov - set(keys)
        self.state["user_overrides"] = sorted(ov)
        settings.save_extra(self.state)

    def save_preset(self, name: str) -> dict:
        name = re.sub(r"[^\w \-]", "", (name or "").strip())[:32]
        if not name:
            return {}
        vals = {k: getattr(config, settings.SCHEMA[k]["attr"]) for k in settings.SCHEMA
                if settings.SCHEMA[k]["section"] in ("brain", "flow", "ears", "voice") and k != "voice_wav"}
        self.state.setdefault("user_presets", {})[name] = vals
        settings.save_extra(self.state)
        log.info("preset saved: %s (%d keys)", name, len(vals))
        return self.state["user_presets"]

    def delete_preset(self, name: str) -> dict:
        self.state.setdefault("user_presets", {}).pop(name, None)
        settings.save_extra(self.state)
        return self.state["user_presets"]

    def apply_preset(self, name: str) -> dict:
        vals = self.state.get("user_presets", {}).get(name) or settings.PRESETS.get(name)
        if not vals:
            return {}
        applied, effects = settings.apply(dict(vals))
        self.mark_user(list(vals))
        log.info("preset applied: %s → %s", name, applied)
        return {"applied": applied, "effects": sorted(effects)}

    # ------------------------------------------------------------ orchestration
    def payload(self) -> dict:
        return {"type": "advisor", "resources": self.resources, "model": self.model, "bench": self.bench,
                "profile": self.profile, "recs": self.recs, "auto": bool(self.state.get("auto_tune", True)),
                "overrides": self.state.get("user_overrides", []), "presets": self.state.get("user_presets", {}),
                "last_autotune": self.state.get("last_autotune"), "busy": self.busy, "phase": self.phase,
                "values": settings.values(), "server": self.server()}

    def work_mode(self) -> bool:
        """A11 work mode is on or switching: the 35B is pinned on purpose. Tuning the voice
        settings to it (survival tier, ears on CPU, 100-token replies) and saving that was
        the O4 #3 bug — the advisor stays out until voice mode is back."""
        w = getattr(self.e, "work", None)
        return bool(w is not None and (getattr(w, "active", False) or getattr(w, "busy", False)))

    async def run(self, *, reason: str, bench: bool = True, auto: Optional[bool] = None) -> dict:
        """Full pass: resources → model → (bench) → profile → recommend → (apply)."""
        if self.busy:
            return self.payload()
        if self.work_mode():
            log.info("advisor: %s pass skipped — work mode is on (the voice settings stay as they are)", reason)
            return {"payload": self.payload(), "applied": None, "skipped": "work mode"}
        self.busy = True
        step = self._step                   # D4 step 3: the panel shows "Measuring 3 / 5" from these pushes
        await step(1)
        try:
            await self.refresh_resources()
            await step(2)
            info = await self.model_info()
            cur = (info.get("current") or {}).get("id", "")
            await step(3)
            if bench and info.get("ok") and cur:
                await self.quick_bench()
            elif not info.get("ok"):
                self.bench = {"ok": False, "error": f"{self.server()} not answering"}
            await step(4)
            self.compute_profile()
            self.recommend()
            await step(5)
            do_auto = self.state.get("auto_tune", True) if auto is None else auto
            result = None
            if do_auto and info.get("ok") and cur:
                result = self.apply()
                if result["applied"]:
                    log.info("auto-tune (%s): %s tier for %s — %s", reason, result["tier"], cur, result["applied"])
                    if self.on_effects:
                        await self.on_effects(result["applied"], set(result["effects"]))
            self.last_model_id = cur
            return {"payload": self.payload(), "applied": result}
        finally:
            self.busy = False
            self.phase = None
            await self._push()

    async def _step(self, n: int) -> None:
        self.phase = {"step": n, "of": 5}
        await self._push()

    async def watch(self) -> None:
        """Every 10 s: if the brain's model changed (Ollama or LM Studio), re-tune."""
        try:
            while True:
                await asyncio.sleep(10)
                if self.work_mode():
                    continue        # O4 #3: the work model is pinned on purpose — not a "model change"
                try:
                    st = await self.e.llm.probe()
                    cur = self.e.llm.model() if st.get("ok") else ""
                    if self.work_mode():
                        continue    # switched while we were probing
                    extra = tuple(st.get("extra") or ())
                    if extra != getattr(self, "_extra_seen", ()):
                        self._extra_seen = extra        # O6: say it once per change, not every 10 s
                        if extra:
                            srv = self.server()
                            how = ("Stop it: " + " ; ".join(f"ollama stop {x}" for x in extra)) if srv == "Ollama" \
                                else "Eject it in LM Studio."
                            msg = (f"{srv} has {', '.join(extra)} loaded as well as {cur} — "
                                   f"it eats VRAM the voice needs. {how}")
                            log.warning("advisor: %s", msg)
                            for s in list(self.listeners):
                                await s.notice(msg, "warn")
                    if cur and cur != self.last_model_id:
                        log.info("advisor: model changed %s → %s — re-tuning", self.last_model_id or "(none)", cur)
                        r = await self.run(reason="model changed")
                        for s in list(self.listeners):
                            await s.notice(f"Model changed to {cur}. " + (
                                f"Auto-tuned to the {r['applied']['tier']} tier." if r.get("applied") and r["applied"]["applied"]
                                else "Settings unchanged (auto-tune off or nothing to change)."))
                    elif self.turns and time.time() - self.last_tuned_at > 120 and self.state.get("auto_tune", True):
                        # drift check on measured data, no bench: soft knobs only
                        await self.refresh_resources()
                        self.compute_profile()
                        recs = self.recommend()
                        ov = set(self.state.get("user_overrides", []))
                        soft = {k: v for k, v in recs["values"].items() if k in ("later_chunk_chars",)
                                and k not in ov and getattr(config, settings.SCHEMA[k]["attr"]) != v}
                        if soft:
                            applied, _ = settings.apply(soft)
                            if applied:
                                self.last_tuned_at = time.time()
                                log.info("auto-tune drift: %s (rtf %s, free %s GB)", applied,
                                         self.profile.get("measured", {}).get("rtf"), self.profile.get("free_gb"))
                                await self._push()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.debug("advisor watch: %s", exc)
        except asyncio.CancelledError:
            pass

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self.watch(), name="ora-advisor")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except Exception:
                pass
            self._task = None

    async def _push(self) -> None:
        p = self.payload()
        for s in list(self.listeners):
            try:
                await s.send_json(p)
            except Exception:
                self.listeners.discard(s)


def _cpu_name() -> str:
    try:
        import platform
        n = platform.processor() or ""
        if os.name == "nt":
            import winreg  # type: ignore
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            n = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        return n
    except Exception:
        return ""
