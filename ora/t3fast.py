"""
A4 O2 — a faster drop-in for Chatterbox Turbo's T3 token loop (instance patch).

Measured 2026-10-08 (clause 0 render breakdown): T3 = 594–1229 ms of a 720–1361 ms
first-clause render; s3gen ~90–130 ms, watermark ~5 ms. The stock loop
(chatterbox 0.1.7, T3.inference_turbo) forces two GPU→CPU syncs per token
(`torch.all(logits == -inf)`, `torch.all(token == stop)`) and runs tqdm, so the
CPU waits for every step to finish before it can queue the next. This version
does the same maths in the same order — identical tokens for the same RNG state —
but only checks for the stop token every SYNC_EVERY steps (trimming anything
generated after it), so kernel launches overlap GPU work. Optional bf16 autocast
on the transformer (off by default; quality A/B behind TTS_T3_BF16).
"""
from __future__ import annotations

import time

SYNC_EVERY = 8
STATS = {"tokens": 0, "ms": 0.0, "steps": 0}


def install(t3, *, sync_every: int = SYNC_EVERY, bf16: bool = False, log=None) -> bool:
    """Patch t3.inference_turbo on this instance. Returns False if the model doesn't look right."""
    import types
    if not hasattr(t3, "inference_turbo") or not hasattr(t3, "tfmr") or not hasattr(t3, "speech_head"):
        return False
    t3._ora_sync_every = max(1, int(sync_every))
    t3._ora_bf16 = bool(bf16)
    t3.inference_turbo = types.MethodType(fast_inference_turbo, t3)
    if log:
        log(f"T3 fast loop on (stop check every {t3._ora_sync_every} tokens{', bf16' if bf16 else ''})")
    return True


def fast_inference_turbo(self, t3_cond, text_tokens, temperature=0.8, top_k=1000, top_p=0.95,
                         repetition_penalty=1.2, max_gen_len=1000):
    import contextlib
    import torch
    import torch.nn.functional as F
    from transformers.generation.logits_process import (
        LogitsProcessorList, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
        TopKLogitsWarper, TopPLogitsWarper)

    t0 = time.perf_counter()
    procs = LogitsProcessorList()
    if temperature > 0 and temperature != 1.0:
        procs.append(TemperatureLogitsWarper(temperature))
    if top_k > 0:
        procs.append(TopKLogitsWarper(top_k))
    if top_p < 1.0:
        procs.append(TopPLogitsWarper(top_p))
    if repetition_penalty != 1.0:
        procs.append(RepetitionPenaltyLogitsProcessor(repetition_penalty))

    stop = int(self.hp.stop_speech_token)
    every = int(getattr(self, "_ora_sync_every", SYNC_EVERY))
    amp = (torch.autocast("cuda", dtype=torch.bfloat16)
           if getattr(self, "_ora_bf16", False) and text_tokens.is_cuda else contextlib.nullcontext())

    speech_start = self.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
    embeds, _ = self.prepare_input_embeds(t3_cond=t3_cond, text_tokens=text_tokens,
                                          speech_tokens=speech_start, cfg_weight=0.0)
    with amp:
        out = self.tfmr(inputs_embeds=embeds, use_cache=True)
    past = out.past_key_values
    logits = self.speech_head(out[0][:, -1:]).float()
    probs = F.softmax(procs(speech_start, logits[:, -1, :]), dim=-1)
    tok = torch.multinomial(probs, num_samples=1)

    # token history in a preallocated buffer (no growing torch.cat per step)
    buf = torch.empty((tok.shape[0], max_gen_len + 1), dtype=tok.dtype, device=tok.device)
    buf[:, 0:1] = tok
    n = 1
    stopped_at = None
    for step in range(max_gen_len):
        emb = self.speech_emb(tok)
        with amp:
            out = self.tfmr(inputs_embeds=emb, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = self.speech_head(out[0]).float()
        probs = F.softmax(procs(buf[:, :n], logits[:, -1, :]), dim=-1)
        tok = torch.multinomial(probs, num_samples=1)
        buf[:, n:n + 1] = tok
        n += 1
        if (step + 1) % every == 0:                 # the only GPU→CPU sync: every `every` tokens
            hit = (buf[0, max(0, n - every - 1):n] == stop).nonzero()
            if hit.numel():
                stopped_at = max(0, n - every - 1) + int(hit[0, 0])
                break
    if stopped_at is None:
        hit = (buf[0, :n] == stop).nonzero()
        stopped_at = int(hit[0, 0]) if hit.numel() else n
    tokens = buf[:, :stopped_at]                    # drop the stop token and anything after it
    STATS["tokens"] = int(tokens.shape[1])
    STATS["steps"] = n
    STATS["ms"] = (time.perf_counter() - t0) * 1000.0
    return tokens


def _stock(t3):
    return type(t3).inference_turbo.__get__(t3)


def install_safe(t3, *, sync_every: int = SYNC_EVERY, bf16: bool = False, log=None) -> bool:
    """install() plus a guard: any error in the fast loop falls back to the stock loop
    for that call and switches the fast loop off for the rest of the run."""
    if not install(t3, sync_every=sync_every, bf16=bf16, log=log):
        return False
    fast = t3.inference_turbo
    state = {"off": False}

    def guarded(*a, **kw):
        # O4 #18: the per-clause timing wrapper sits on top of this during a timed render, so
        # uninstall() used to delete the timer and the wrapper then put `guarded` back — the
        # fast loop failed and re-ran on every first clause. A flag makes the fallback stick.
        if state["off"]:
            return _stock(t3)(*a, **kw)
        try:
            return fast(*a, **kw)
        except Exception as exc:
            state["off"] = True
            uninstall(t3)
            if log:
                log(f"T3 fast loop failed ({type(exc).__name__}: {exc}) — back to the stock loop", "warning")
            return _stock(t3)(*a, **kw)
    t3.inference_turbo = guarded
    t3._ora_fast = True
    return True


def uninstall(t3) -> None:
    if "inference_turbo" in getattr(t3, "__dict__", {}):
        del t3.__dict__["inference_turbo"]
    t3._ora_fast = False


def verify(model, text: str = "Here is a quick check that both loops agree.", seed: int = 1234) -> dict:
    """Same text, same seed through the stock loop and the fast loop: tokens must match.
    Returns {same, tokens, stock_ms, fast_ms}. Called once per run at idle (shape warm-up)."""
    import torch
    from chatterbox.tts_turbo import punc_norm
    t3 = model.t3
    toks = model.tokenizer(punc_norm(text), return_tensors="pt", padding=True, truncation=True).input_ids.to(model.device)
    kw = dict(t3_cond=model.conds.t3, text_tokens=toks, temperature=0.8, top_k=1000, top_p=0.95, repetition_penalty=1.2)
    cuda = torch.cuda.is_available() and toks.is_cuda

    def run(fn):
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            out = fn(**kw)
        if cuda:
            torch.cuda.synchronize()
        return out, (time.perf_counter() - t) * 1000.0

    a, ms_a = run(_stock(t3))
    b, ms_b = run(t3.inference_turbo)
    same = a.shape == b.shape and bool((a == b).all())
    return {"same": same, "tokens": int(a.shape[-1]), "fast_tokens": int(b.shape[-1]),
            "stock_ms": round(ms_a), "fast_ms": round(ms_b)}
