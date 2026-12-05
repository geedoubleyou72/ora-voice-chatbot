"""
The TTS worker process. Chatterbox lives here and nowhere else, so its
Python-side token loop can never hold the server's GIL while VAD or Whisper
need it.

Protocol (multiprocessing Pipes, pickled tuples):

  parent → child (cmd):
    ("say",    turn, seq, text, params)     params: temperature, cfg_weight, exaggeration
    ("cancel", turn)                        drop every queued clause of that turn
    ("voice",  path, exaggeration)          re-condition on a reference wav
    ("warm",)                               throwaway generation
    ("quit",)

  child → parent (evt):
    ("ready",  info)                        info: engine, sr, device, load_s
    ("audio",  turn, seq, pcm_bytes, gen_ms, audio_s)   int16 @ sr
    ("done",   turn, seq)                   nothing more for this clause
    ("skipped", turn, seq)                  cancelled before it started
    ("voice_ok", path, ms) / ("voice_err", path, msg)
    ("warm_ok", ms)
    ("error",  turn, seq, msg)
    ("log",    level, msg)

Commands are drained with poll() before every generation, so a cancel that
arrives while a clause renders takes effect the moment that clause finishes —
at Turbo speeds that is well under half a second.
"""
from __future__ import annotations

import collections
import os
import time
import traceback
from pathlib import Path
from typing import Optional


def _log(evt, level: str, msg: str) -> None:
    try:
        evt.send(("log", level, msg))
    except Exception:
        pass


def _hf_offline_if_cached(pattern: str, evt) -> bool:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cached = list((hub / "hub").glob(pattern))
    if cached and not os.environ.get("HF_HUB_OFFLINE"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        _log(evt, "info", "weights cached — loading offline")
        return True
    return False


def _resolve_device(setting: str) -> str:
    s = (setting or "auto").lower()
    try:
        import torch
        have = torch.cuda.is_available()
    except Exception:
        have = False
    if s == "cuda":
        return "cuda" if have else "cpu"
    if s == "cpu":
        return "cpu"
    return "cuda" if have else "cpu"


_LEAD_SIL_TOKENS = 3      # set from init["lead_sil_tokens"] in main()
_DROP_LAST_TOKEN = True   # A15: set from init["drop_last_token"] — trim the end-of-clause noise token
SAMPLES_PER_TOKEN = 960   # S3Gen: 24 kHz / 25 speech tokens per second
S3GEN_SIL_ID = 4299       # chatterbox.models.s3gen.const.S3GEN_SIL (checked at install)


def trailing_run(tokens, value) -> int:
    """How many `value` tokens end the 1-D sequence."""
    n = 0
    for i in range(len(tokens) - 1, -1, -1):
        if int(tokens[i]) != value:
            break
        n += 1
    return n


def drop_last_speech_token(tokens, sil: int, cat):
    """Turbo: [speech…, SIL×k] → [speech[:-1]…, SIL×k]. Never empties the speech. `cat` joins
    two 1-D pieces (torch.cat / numpy.concatenate). Returns (tokens, dropped?)."""
    k = trailing_run(tokens, sil)
    speech = len(tokens) - k
    if speech < 2:
        return tokens, False
    return cat([tokens[:speech - 1], tokens[speech:]]), True


def keep_samples(n_tokens: int, per_token: int = SAMPLES_PER_TOKEN) -> int:
    """Classic: audio to keep = all but the last token's (upstream mtl_tts.py @5de7a54)."""
    return max(1, int(n_tokens) - 1) * int(per_token)
_T3_FAST = True           # A4 O2: set from init["t3_fast"] — fewer GPU syncs in Turbo's token loop
_T3_BF16 = False          # A4 O2: set from init["t3_bf16"] — bf16 autocast on T3 (quality A/B, off)


class Engine:
    """Uniform wrapper over ChatterboxTurboTTS / ChatterboxTTS."""

    def __init__(self, kind: str, device: str, evt):
        self.kind = kind
        self.device = device
        self.evt = evt
        self.model = None
        self.sr = 24000
        self._cond_key = None

    _cls = None
    _offline = False

    def preimport(self) -> float:
        """CPU-only part of the load: torch + chatterbox imports (transformers,
        diffusers, librosa). Runs while the server warms its ears, before this
        process touches the GPU. Returns ms."""
        t0 = time.time()
        if self.kind == "turbo":
            self._offline = _hf_offline_if_cached("models--ResembleAI--chatterbox-turbo*", self.evt)
            from chatterbox.tts_turbo import ChatterboxTurboTTS as Cls
        else:
            self._offline = _hf_offline_if_cached("models--ResembleAI--chatterbox", self.evt)
            from chatterbox.tts import ChatterboxTTS as Cls
        self._cls = Cls
        return (time.time() - t0) * 1000.0

    def load(self) -> None:
        if self._cls is None:
            self.preimport()
        t0 = time.time()
        Cls, offline = self._cls, self._offline
        try:
            self.model = Cls.from_pretrained(device=self.device)
        except Exception:
            if offline:
                _log(self.evt, "warning", "offline load failed — retrying with network")
                os.environ.pop("HF_HUB_OFFLINE", None)
                self.model = Cls.from_pretrained(device=self.device)
            else:
                raise
        self.sr = int(getattr(self.model, "sr", 24000))
        _log(self.evt, "info", f"{self.kind} loaded on {self.device} in {time.time()-t0:.1f}s (sr={self.sr})")
        self._watermarker_to_device()
        self._lead_silence()
        self._tail_trim()
        self._t3_fast()

    _t3_checked = False

    def _t3_fast(self) -> None:
        if self.kind != "turbo" or not _T3_FAST or getattr(self.model, "t3", None) is None:
            return
        try:
            from ora import t3fast
            t3fast.install_safe(self.model.t3, bf16=_T3_BF16,
                                log=lambda m, lvl="info": _log(self.evt, lvl, m))
        except Exception as exc:
            _log(self.evt, "warning", f"T3 fast loop not installed: {exc}")

    def check_t3_fast(self) -> None:
        """Once per run, at idle: stock vs fast loop on the same seed must give the same tokens."""
        t3 = getattr(self.model, "t3", None)
        if self._t3_checked or self.kind != "turbo" or not getattr(t3, "_ora_fast", False):
            return
        self._t3_checked = True
        try:
            from ora import t3fast
            r = t3fast.verify(self.model)
            if r["same"]:
                _log(self.evt, "info", f"T3 fast loop verified: identical {r['tokens']} tokens — stock {r['stock_ms']} ms, "
                                       f"fast {r['fast_ms']} ms")
            else:
                t3fast.uninstall(t3)
                _log(self.evt, "warning", f"T3 fast loop differs from stock ({r['tokens']} vs {r['fast_tokens']} tokens) "
                                          f"— switched off for this run")
        except Exception as exc:
            _log(self.evt, "warning", f"T3 fast loop check failed ({exc}) — leaving it on, guarded")

    def _lead_silence(self) -> None:
        """Turbo appends 3 silence tokens after the speech but none before it, and
        s3gen then zeroes the first 20 ms and fades in the next 20 ms of every
        render (trim_fade, "to reduce spillover from the reference clip"). Turbo
        starts speaking on its first frame, so that fade erased first-word onsets
        ("Painting now" was heard back as "Heating now"). Put silence tokens in
        front too, so the fade lands on silence. Instance-level, Turbo only."""
        n = int(_LEAD_SIL_TOKENS)
        s3 = getattr(self.model, "s3gen", None)
        if self.kind != "turbo" or s3 is None or n <= 0:
            return
        try:
            import torch
            from chatterbox.models.s3gen.const import S3GEN_SIL
        except Exception as exc:
            _log(self.evt, "warning", f"lead silence not applied: {exc}")
            return
        orig = s3.inference

        def inference(*a, **kw):
            st = kw.get("speech_tokens")
            if st is not None and hasattr(st, "dim"):
                sil = torch.full((n,), S3GEN_SIL, dtype=st.dtype, device=st.device)
                kw["speech_tokens"] = torch.cat([sil, st]) if st.dim() == 1 else \
                    torch.cat([sil.unsqueeze(0).expand(st.shape[0], n), st], dim=1)
            return orig(*a, **kw)
        s3.inference = inference
        _log(self.evt, "info", f"turbo: {n} silence tokens ({n * 40} ms) before speech — first-word onsets clear the trim fade")

    def _tail_trim(self) -> None:
        """A15: T3 emits its last speech token just before EOS with degraded attention; S3Gen
        decodes it to ~40 ms of noise at the end of every clause (Resemble fixed this for the
        multilingual model only, chatterbox master @5de7a54 — Grant heard it as odd sounds at
        sentence ends). Classic: cut that token's audio off the render (upstream's exact fix).
        Turbo: drop the token itself, ahead of its 3 trailing silence tokens."""
        s3 = getattr(self.model, "s3gen", None)
        if not _DROP_LAST_TOKEN or s3 is None:
            return
        try:
            import torch
            try:
                from chatterbox.models.s3gen.const import S3GEN_SIL as sil
            except Exception:
                sil = S3GEN_SIL_ID
        except Exception as exc:
            _log(self.evt, "warning", f"end-of-clause trim not applied: {exc}")
            return
        orig = s3.inference
        turbo = self.kind == "turbo"
        cat = lambda parts: torch.cat(parts)  # noqa: E731

        def inference(*a, **kw):
            st = kw.get("speech_tokens")
            if st is None or not hasattr(st, "dim") or st.dim() != 1:
                return orig(*a, **kw)
            if turbo and trailing_run(st, sil) > 0:
                kw["speech_tokens"], _ = drop_last_speech_token(st, sil, cat)
                return orig(*a, **kw)
            out = orig(*a, **kw)
            try:
                wav = out[0] if isinstance(out, tuple) else out
                cut = wav[..., :keep_samples(int(st.shape[-1]))]
                return (cut,) + tuple(out[1:]) if isinstance(out, tuple) else cut
            except Exception:
                return out
        s3.inference = inference
        _log(self.evt, "info", f"{self.kind}: end-of-clause noise token trimmed "
                               f"({'dropped before the trailing silence' if turbo else 'last 40 ms of each render cut'})")

    def _watermarker_to_device(self) -> None:
        """chatterbox builds its Perth watermarker on the CPU, so every clause ran
        a neural net + STFT on the CPU. Keep the watermark; run it on the GPU."""
        wm = getattr(self.model, "watermarker", None)
        net = getattr(wm, "perth_net", None)
        if net is None:
            return
        t0 = time.time()
        try:
            if self.device != "cpu":
                wm.perth_net = net.to(self.device)
            import numpy as np
            wm.apply_watermark(np.zeros(self.sr // 2, dtype=np.float32), sample_rate=self.sr)   # first call: librosa/soxr + kernels
            _log(self.evt, "info", f"watermarker on {self.device}, warm in {(time.time()-t0)*1000:.0f} ms")
        except Exception as exc:
            _log(self.evt, "warning", f"watermarker warm failed ({exc}) — left as is")

    _first_gen_done = False

    def _timed_first_generate(self, text: str, kw: dict, label: str = "first render"):
        """First render in a fresh worker is the slow one. Log where the time goes.
        A4 O2: also used for every reply's clause 0 (the only render anyone waits for)."""
        import torch
        parts = {}
        def wrap(obj, name, label):
            fn = getattr(obj, name, None)
            if fn is None:
                return None
            def inner(*a, **k):
                t = time.perf_counter()
                r = fn(*a, **k)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                parts[label] = parts.get(label, 0.0) + (time.perf_counter() - t) * 1000
                return r
            setattr(obj, name, inner)
            return fn
        targets = [(getattr(self.model, "t3", None), "inference_turbo" if self.kind == "turbo" else "inference", "t3"),
                   (getattr(self.model, "s3gen", None), "inference", "s3gen"),
                   (getattr(self.model, "watermarker", None), "apply_watermark", "watermark")]
        saved = [(o, n, n in getattr(o, "__dict__", {}), wrap(o, n, l)) for o, n, l in targets if o is not None]
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                return self.model.generate(text, **kw)
        finally:
            for o, n, had_own, fn in saved:  # drop the timing wrapper; keep an instance-level patch (lead silence)
                if fn is not None and had_own:
                    setattr(o, n, fn)
                elif fn is not None and n in getattr(o, "__dict__", {}):
                    try:
                        delattr(o, n)
                    except Exception:
                        setattr(o, n, fn)
            total = (time.perf_counter() - t0) * 1000
            other = total - sum(parts.values())
            extra = ""
            try:
                from ora import t3fast
                if getattr(getattr(self.model, "t3", None), "_ora_fast", False) and t3fast.STATS["tokens"]:
                    s = t3fast.STATS
                    extra = f" [fast T3: {s['tokens']} tokens, {s['ms'] / max(1, s['steps']):.1f} ms/token]"
            except Exception:
                pass
            _log(self.evt, "info", "%s %.0f ms (%d chars) — %s, other %.0f ms%s" % (
                label, total, len(text), ", ".join(f"{k} {v:.0f} ms" for k, v in parts.items()), other, extra))

    cache_dir: Optional[Path] = None

    def _cond_file(self, path: str, exaggeration: float) -> Optional[Path]:
        """Disk cache for prepared conditionals, keyed on the wav's bytes."""
        if self.cache_dir is None:
            return None
        import hashlib
        h = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]
        tag = "" if self.kind == "turbo" else f"-x{round(float(exaggeration), 3)}"
        return self.cache_dir / "voice" / f"{self.kind}-{h}{tag}.pt"

    def condition(self, path: str, exaggeration: float) -> float:
        """Prepare voice conditionals once; returns ms. Empty path = built-in.
        Prepared conditionals are cached on disk — a cold prepare costs
        15-18 s on wut-da-shop (librosa/numba JIT), a cache load ~50 ms."""
        key = (path or "", round(float(exaggeration), 3))
        if key == self._cond_key:
            return 0.0
        t0 = time.time()
        if path:
            if not Path(path).exists():
                raise FileNotFoundError(path)
            f = None
            try:
                f = self._cond_file(path, exaggeration)
            except Exception as exc:
                _log(self.evt, "warning", f"voice cache key failed: {exc}")
            if f is not None and f.exists() and self._load_conds(f):
                _log(self.evt, "info", f"voice conditionals from cache ({f.name})")
            else:
                if self.kind == "turbo":
                    self.model.prepare_conditionals(path)
                else:
                    self.model.prepare_conditionals(path, exaggeration=float(exaggeration))
                if f is not None:
                    self._save_conds(f)
        self._cond_key = key
        return (time.time() - t0) * 1000.0

    def _save_conds(self, f: Path) -> None:
        try:
            conds = getattr(self.model, "conds", None)
            if conds is None or not hasattr(conds, "save"):
                return
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            conds.save(tmp)
            os.replace(tmp, f)
        except Exception as exc:
            _log(self.evt, "warning", f"voice cache save failed: {exc}")

    def _load_conds(self, f: Path) -> bool:
        try:
            cur = getattr(self.model, "conds", None)
            cls = type(cur) if cur is not None else None
            if cls is None or not hasattr(cls, "load"):
                return False
            self.model.conds = cls.load(f, map_location=self.device).to(self.device)
            return True
        except Exception as exc:
            _log(self.evt, "warning", f"voice cache unreadable ({exc}) — re-preparing")
            try:
                f.unlink()
            except Exception:
                pass
            return False

    def move(self, dev: str) -> int:
        """Park (dev="cpu") or restore (dev=self.device) every torch module the
        model holds, so an image model can have the GPU. Returns modules moved."""
        import torch
        m, n = self.model, 0
        if m is None:
            return 0
        for name, obj in list(vars(m).items()):
            if isinstance(obj, torch.nn.Module):
                setattr(m, name, obj.to(dev)); n += 1
        conds = getattr(m, "conds", None)
        if conds is not None and hasattr(conds, "to"):
            m.conds = conds.to(dev)
        wm = getattr(m, "watermarker", None)
        if wm is not None and isinstance(getattr(wm, "perth_net", None), torch.nn.Module):
            wm.perth_net = wm.perth_net.to(dev); n += 1
        if hasattr(m, "device"):
            m.device = dev
        if dev == "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return n

    def generate(self, text: str, params: dict, timed: bool = False):
        import torch
        kw = {"temperature": float(params.get("temperature", 0.8))}
        if self.kind == "classic":
            kw["cfg_weight"] = float(params.get("cfg_weight", 0.3))
            kw["exaggeration"] = float(params.get("exaggeration", 0.5))
        if not self._first_gen_done:
            self._first_gen_done = True
            wav = self._timed_first_generate(text, kw)
        elif timed:
            wav = self._timed_first_generate(text, kw, label="clause 0 render")
        else:
            with torch.inference_mode():
                wav = self.model.generate(text, **kw)
        if hasattr(wav, "detach"):
            wav = wav.detach().float().cpu().numpy()
        import numpy as np
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        return wav


class FakeEngine(Engine):
    """`tts_engine=fake`: a tone generator for pipeline tests without a GPU.
    Speaks ~60 ms per character so timing behaves like real speech."""

    def move(self, dev: str) -> int:
        time.sleep(0.05)
        self._moves = getattr(self, "_moves", 0) + 1
        if self._moves == 2 and os.environ.get("ORA_FAKE_UNPARK_FAIL"):
            raise RuntimeError("CUDA out of memory (fake)")    # tests: the first unpark (move #2) fails
        self.at = dev
        return 1

    def load(self) -> None:
        self.sr = 24000
        if self.kind != "fake":          # test engines ("fake-b"): behave like a slow real load
            time.sleep(0.8)
        _log(self.evt, "info", f"{self.kind} engine loaded (tone generator)")

    def condition(self, path: str, exaggeration: float) -> float:
        self._cond_key = (path or "", exaggeration)
        return 1.0

    def generate(self, text: str, params: dict, timed: bool = False):
        import numpy as np
        n = int(self.sr * max(0.15, 0.06 * len(text)))
        t = np.arange(n, dtype=np.float32) / self.sr
        freq = 220.0 + 30.0 * (len(text) % 7)
        wav = 0.3 * np.sin(2 * np.pi * freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t))
        time.sleep(min(0.25, 0.004 * len(text)))    # pretend to compute
        return wav.astype(np.float32)


WARM_SETTLE_S = 1.2


class _LockedConn:
    """The event pipe, safe to send on from the loader/prewarm threads."""

    def __init__(self, conn):
        import threading
        self._c = conn
        self._lock = threading.Lock()

    def send(self, msg) -> None:
        with self._lock:
            self._c.send(msg)

    def __getattr__(self, name):
        return getattr(self._c, name)


def _cuda_fast_math(device: str) -> str:
    """TF32 for fp32 matmuls/convs: 2-3x tensor-core throughput on the 5080,
    inaudible for TTS. cudnn.benchmark stays off — clause lengths vary, so it
    would re-tune on every new shape."""
    if device == "cpu":
        return ""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return "CUDA: TF32 matmul/conv on, float32 matmul precision high"


def _prewarm_cuda(device: str) -> str:
    """Every fresh process pays a one-time CUDA cost (context, cuBLAS/cuDNN/cuFFT
    handles, lazy kernel-module loads): 12-15 s on wut-da-shop, first seen inside
    the first render (log 2026-09-23 20:44: t3 7.1 s, s3gen 2.8 s). Touch the
    same op families on a side thread while the weights load from disk."""
    if device == "cpu":
        return ""
    import torch
    t0 = time.time()
    x = torch.randn(1, 64, 1024, device=device)
    with torch.inference_mode():
        torch.nn.functional.conv1d(x, torch.randn(64, 64, 7, device=device), padding=3)
        torch.nn.functional.conv_transpose1d(x, torch.randn(64, 32, 16, device=device), stride=8)
        q = torch.randn(1, 16, 128, 64, device=device)
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.randn(256, 1024, device=device) @ torch.randn(1024, 1024, device=device)
        torch.stft(torch.randn(24000, device=device), n_fft=1024, hop_length=256,
                   window=torch.hann_window(1024, device=device), return_complex=True)
        torch.nn.functional.layer_norm(x, (1024,))
        torch.nn.functional.silu(x)
        for dt in (torch.float16, torch.bfloat16):
            (torch.randn(64, 64, device=device, dtype=dt) @ torch.randn(64, 64, device=device, dtype=dt))
    torch.cuda.synchronize()
    return f"CUDA kernels pre-warmed in {(time.time()-t0)*1000:.0f} ms (parallel to model load)"


def _prewarm_audio_libs(evt, device: str = "cpu"):
    """librosa is lazy-loaded and its first resample (used by the output
    watermarker on every clause) pays the import + JIT cost. Pay it on a side
    thread while the model weights load instead of inside the first render."""
    import threading
    result: list = []          # the pipe is not thread-safe: the main thread logs this

    def work():
        t0 = time.time()
        try:
            msg = _prewarm_cuda(device)
            if msg:
                result.append(("info", msg))
        except Exception as exc:
            result.append(("warning", f"CUDA pre-warm skipped: {exc}"))
        t0 = time.time()
        try:
            import numpy as np
            import librosa
            librosa.resample(np.zeros(4800, dtype=np.float32), orig_sr=24000, target_sr=32000)
            result.append(("info", f"audio libs pre-warmed in {(time.time()-t0)*1000:.0f} ms (parallel to model load)"))
        except Exception as exc:
            result.append(("warning", f"audio lib pre-warm skipped: {exc}"))
    th = threading.Thread(target=work, name="ora-prewarm", daemon=True)
    th.start()
    return th, result


SHAPE_WARM_TEXT = ("Sure, here's the short version of what I found, and then we can "
                   "go through the details together if you want.")


def main(cmd, evt, init: dict, gpu_gate=None) -> None:
    """Entry point run inside the spawned process.

    gpu_gate: optional multiprocessing Event. At boot the server sets it once
    its own speech-to-text is loaded and warm; until then this process only
    imports (CPU). Hedge against two processes doing first-time CUDA work at
    once (STT warm-up was 0.28 s on some boots, 20 s on others — 9/22 logs).
    Capped by init["gpu_gate_s"] so a slow STT never parks the voice for long."""
    import numpy as np
    import threading
    global _LEAD_SIL_TOKENS, _T3_FAST, _T3_BF16, _DROP_LAST_TOKEN
    _LEAD_SIL_TOKENS = int(init.get("lead_sil_tokens", 3))
    _DROP_LAST_TOKEN = bool(init.get("drop_last_token", True))
    _T3_FAST = bool(init.get("t3_fast", True))
    _T3_BF16 = bool(init.get("t3_bf16", False))
    evt = _LockedConn(evt)
    from . import winconsole                      # A4 O3: closing the console must not kill the voice before the server stops it
    winconsole.install_worker()
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(init.get("cache_dir", ".")) / "numba"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import logging
    logging.basicConfig(level=logging.WARNING)
    for n in ("numba", "httpx", "huggingface_hub", "torch", "transformers"):
        logging.getLogger(n).setLevel(logging.WARNING)

    from . import audio as A

    kind = init.get("engine", "turbo")
    if kind == "fake":
        device = "cpu"
        engine = FakeEngine("fake", device, evt)
    else:
        device = _resolve_device(init.get("device", "auto"))
        engine = Engine(kind, device, evt)
    engine.cache_dir = Path(init["cache_dir"]) if init.get("cache_dir") else None
    t_spawn = time.time()
    try:
        if kind != "fake":
            ms = engine.preimport()
            _log(evt, "info", f"imports done in {ms:.0f} ms (CPU only, GPU untouched)")
    except Exception as exc:
        evt.send(("error", 0, 0, f"TTS load failed: {exc}\n{traceback.format_exc()[-800:]}"))
        return
    if gpu_gate is not None:
        t0 = time.time()
        opened = gpu_gate.wait(timeout=float(init.get("gpu_gate_s", 6.0)))
        waited = (time.time() - t0) * 1000.0
        if waited >= 50 or not opened:
            _log(evt, "info" if opened else "warning",
                 f"waited {waited:.0f} ms for the server's ears before using the GPU" + ("" if opened else " — gate timed out, going ahead"))
    if kind != "fake":
        try:
            m = _cuda_fast_math(device)
            if m:
                _log(evt, "info", m)
        except Exception as exc:
            _log(evt, "warning", f"TF32 not enabled: {exc}")
    prewarm = _prewarm_audio_libs(evt, device) if kind != "fake" else None   # CUDA + librosa cold start, parallel to the load
    try:
        engine.load()
    except Exception as exc:
        evt.send(("error", 0, 0, f"TTS load failed: {exc}\n{traceback.format_exc()[-800:]}"))
        return

    if prewarm:
        # Finish the pre-warm before the first render: it must not run alongside it,
        # and its result lines are only logged here (the pipe is main-thread only).
        t0 = time.time()
        prewarm[0].join(timeout=20.0)
        if prewarm[0].is_alive():
            _log(evt, "warning", "pre-warm still running after 20 s — continuing without it")
        elif (time.time() - t0) > 0.05:
            _log(evt, "info", f"waited {(time.time()-t0)*1000:.0f} ms for the pre-warm after the model load")
        for lvl, m in list(prewarm[1]):
            _log(evt, lvl, m)
    _log(evt, "info", f"engine up {time.time()-t_spawn:.1f}s after process start")

    E = {"cur": engine}                          # the engine serving speech right now
    loaded = {engine.kind: engine}               # engines kept hot in this process (max 2)
    voice_now = {"path": init.get("voice", ""), "exag": init.get("exaggeration", 0.5)}
    swap = {"thread": None, "kind": None, "result": None}

    def load_engine_bg(new_kind: str) -> None:
        """Load + condition + warm a second engine on a side thread while the
        current one keeps talking. The CUDA context is already warm here, so
        this skips the per-process cold start a worker restart pays."""
        t0 = time.time()
        try:
            e = FakeEngine(new_kind, "cpu", evt) if new_kind.startswith("fake") else Engine(new_kind, device if device != "cpu" else _resolve_device("auto"), evt)
            e.cache_dir = engine.cache_dir
            e.load()
            if voice_now["path"]:
                e.condition(voice_now["path"], voice_now["exag"])
            e.generate("Warming up.", {"temperature": 0.5})     # its own first-render cost, off the critical path
            swap["result"] = ("ok", e, time.time() - t0, new_kind)
        except Exception as exc:
            swap["result"] = ("err", f"{exc}"[:300], time.time() - t0, new_kind)

    def request_engine(want: str) -> None:
        cur = E["cur"]
        if want == cur.kind:
            evt.send(("engine_ok", want, {"engine": want, "sr": cur.sr, "device": cur.device, "load_s": 0.0, "hot": True}))
        elif want in loaded:                             # already hot: instant switch
            e = loaded[want]
            try:
                if voice_now["path"]:
                    e.condition(voice_now["path"], voice_now["exag"])
                E["cur"] = e
                evt.send(("engine_ok", want, {"engine": want, "sr": e.sr, "device": e.device, "load_s": 0.0, "hot": True}))
            except Exception as exc:
                evt.send(("engine_err", want, f"{exc}"[:300]))
        elif swap["thread"] is None:
            swap["kind"] = want
            swap["thread"] = threading.Thread(target=load_engine_bg, args=(want,), name="ora-engine-load", daemon=True)
            swap["thread"].start()
            _log(evt, "info", f"loading {want} in the background — {cur.kind} keeps talking")
        else:
            swap["kind"] = want                          # retarget; handled when the running load ends

    def finish_swap() -> None:
        res, swap["result"], swap["thread"] = swap["result"], None, None
        k = res[3]
        if res[0] == "ok":
            e, prev = res[1], E["cur"]
            loaded[k] = e
            E["cur"] = e
            for old in [x for x in list(loaded) if x not in (k, prev.kind)]:
                loaded.pop(old, None)                    # keep the new engine + the one we came from (instant switch back)
            import gc
            gc.collect()
            evt.send(("engine_ok", k, {"engine": k, "sr": e.sr, "device": e.device, "load_s": round(res[2], 1), "hot": False}))
        else:
            evt.send(("engine_err", k, res[1]))
        if swap["kind"] and swap["kind"] != k:           # he changed his mind mid-load
            request_engine(swap["kind"])

    try:
        if init.get("voice"):
            ms = engine.condition(init["voice"], init.get("exaggeration", 0.5))
            evt.send(("voice_ok", init["voice"], ms))
    except Exception as exc:
        evt.send(("voice_err", init.get("voice", ""), str(exc)[:200]))

    evt.send(("ready", {"engine": engine.kind, "sr": engine.sr, "device": device}))

    fade_ms = float(init.get("edge_fade_ms", 6))
    first_lead_ms = float(init.get("first_lead_ms", 120))
    dbg = {"left": 0 if kind.startswith("fake") else int(init.get("debug_clause0", 0)), "dir": init.get("debug_dir") or ""}

    def _clause0_debug(wav, sr, turn, text, lo, hi, padded_ms=0.0) -> None:
        """First word clipped? Log where the first sound is in the raw render, how
        much silence was added in front, and keep the raw render (before trim/fade)
        so the app can transcribe it back ("clause0" event)."""
        if dbg["left"] <= 0:
            return                                     # A4 O4: diagnosis off → no per-reply log line either
        try:
            idx = np.nonzero(np.abs(wav) > 0.004)[0]
            onset = idx[0] / sr * 1000.0 if idx.size else 0.0
            _log(evt, "info", f"clause 0 t{turn}: {text[:40]!r} raw {wav.size / sr:.2f}s, first sound at {onset:.0f} ms, "
                              f"trimmed lead {lo / sr * 1000:.0f} ms / tail {(wav.size - hi) / sr * 1000:.0f} ms, "
                              f"silence added {padded_ms:.0f} ms")
            if dbg["left"] > 0 and dbg["dir"]:
                import wave
                d = Path(dbg["dir"]); d.mkdir(parents=True, exist_ok=True)
                path = d / f"{time.strftime('%Y%m%d-%H%M%S')}-t{turn}.wav"
                with wave.open(str(path), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                    w.writeframes(A.f32_to_i16(wav).tobytes())
                dbg["left"] -= 1
                evt.send(("clause0", turn, text, str(path)))
        except Exception as exc:
            _log(evt, "warning", f"clause 0 debug failed: {exc}")
    queue: collections.deque = collections.deque()
    cancelled: set[int] = set()

    parked = {"on": False}

    def park(on: bool) -> tuple[float, int]:
        """A8 VRAM hand-off: every hot engine to the CPU (on) or back (off)."""
        t0 = time.time()
        n = 0
        for e in list(loaded.values()):
            n += e.move("cpu" if on else e.device)
        parked["on"] = on
        return (time.time() - t0) * 1000.0, n

    def ensure_unparked() -> None:
        if parked["on"]:
            ms, _ = park(False)
            _log(evt, "warning", f"speech requested while parked — voice restored first ({ms:.0f} ms)")
            evt.send(("unparked", ms, 0))

    warm_state = {"msg": None, "due": 0.0, "done_once": False,
                  # one throw-away render of a reply-length sentence right after the
                  # greeting warm: the greeting is short, so turn 1 used to pay the
                  # rest of the cold start (9/23: first audio 1788 ms, rtf 0.76)
                  "shape": bool(init.get("shape_warm", kind != "fake" and not kind.startswith("fake")))}

    def drain(timeout: Optional[float]) -> bool:
        """Pull every pending command. timeout None = block for the first one,
        0 = don't wait, >0 = wait up to that long. Returns False on quit."""
        first = True
        while (first and (timeout is None or (timeout > 0 and cmd.poll(timeout)))) or cmd.poll():
            first = False
            try:
                msg = cmd.recv()
            except (EOFError, OSError):
                return False
            op = msg[0]
            if op == "quit":
                return False
            if op == "say":
                _, turn, seq, text, params = msg
                if turn in cancelled:
                    evt.send(("skipped", turn, seq))
                else:
                    queue.append((turn, seq, text, params))
            elif op == "cancel":
                turn = msg[1]
                cancelled.add(turn)
                if len(cancelled) > 64:
                    cancelled.discard(min(cancelled))
                keep = collections.deque()
                for item in queue:
                    if item[0] == turn:
                        evt.send(("skipped", item[0], item[1]))
                    else:
                        keep.append(item)
                queue.clear()
                queue.extend(keep)
            elif op == "voice":
                _, path, exaggeration = msg
                voice_now["path"], voice_now["exag"] = path, exaggeration
                try:
                    ms = E["cur"].condition(path, exaggeration)
                    evt.send(("voice_ok", path, ms))
                except Exception as exc:
                    evt.send(("voice_err", path, str(exc)[:200]))
            elif op == "engine":
                request_engine(msg[1])
            elif op == "park":
                try:
                    if swap["thread"] is not None:
                        swap["thread"].join(timeout=120)     # never park around a half-loaded engine
                        if swap["result"] is not None:
                            finish_swap()
                    ms, n = park(True)
                    evt.send(("parked", ms, n))
                except Exception as exc:
                    evt.send(("park_err", f"{exc}"[:300]))
            elif op == "unpark":
                try:
                    ms, n = park(False)
                    evt.send(("unparked", ms, n))
                except Exception as exc:
                    evt.send(("park_err", f"{exc}"[:300]))
            elif op == "prerender":
                # A7 filler lines: ("prerender", [(text, key), ...], params). Lowest
                # priority — rendered one per idle pass, after warm-ups, never
                # in front of speech. A newer request replaces the old list.
                pre_state["items"] = list(msg[1] or [])
                pre_state["params"] = msg[2] if len(msg) > 2 and msg[2] else {"temperature": 0.5}
            elif op == "warm":
                # Deferred + coalesced: only the latest warm runs, only when no
                # speech is queued, and (after the boot warm) only once settings
                # have been still for WARM_SETTLE_S — a slider drag or a voice
                # switch never parks a render in front of a reply.
                warm_state["msg"] = msg
                warm_state["due"] = time.time() + (WARM_SETTLE_S if warm_state["done_once"] else 0.0)
        return True

    def run_warm(msg) -> None:
        # ("warm",) or ("warm", text, params, key): the warm-up render IS
        # the greeting, so the first thing ORA says costs zero generation.
        text = msg[1] if len(msg) > 1 and msg[1] else ""
        params = msg[2] if len(msg) > 2 and msg[2] else {"temperature": 0.5}
        key = msg[3] if len(msg) > 3 else None
        t0 = time.time()
        try:
            ensure_unparked()
            eng = E["cur"]
            wav = eng.generate(text or "Warming up the voice.", params)
            pcm, audio_s = None, 0.0
            if text:
                wav = A.trim_silence(wav, eng.sr, lead_keep_ms=first_lead_ms)   # the greeting is a first clause too
                wav, _ = A.ensure_lead(wav, eng.sr, first_lead_ms)
                wav = A.edge_fade(wav, eng.sr, fade_ms)
                audio_s = wav.size / eng.sr
                pcm = A.f32_to_i16(wav).tobytes()
            evt.send(("warm_ok", (time.time() - t0) * 1000.0, key, pcm, audio_s))
        except Exception as exc:
            evt.send(("warm_ok", -1.0, None, None, 0.0))
            _log(evt, "warning", f"warmup failed: {exc}")
        if not warm_state["done_once"] and warm_state["shape"]:
            warm_state["shape"] = "due"
        warm_state["done_once"] = True

    pre_state = {"items": [], "params": None}

    def run_prerender() -> None:
        text, key = pre_state["items"].pop(0)
        t0 = time.time()
        try:
            ensure_unparked()
            eng = E["cur"]
            wav = eng.generate(text, pre_state["params"] or {"temperature": 0.5})
            wav = A.trim_silence(wav, eng.sr, lead_keep_ms=first_lead_ms)      # plays as a first clause
            wav, _ = A.ensure_lead(wav, eng.sr, first_lead_ms)
            wav = A.edge_fade(wav, eng.sr, fade_ms)
            evt.send(("prerender_ok", key, A.f32_to_i16(wav).tobytes(), wav.size / eng.sr,
                      (time.time() - t0) * 1000.0))
        except Exception as exc:
            _log(evt, "warning", f"pre-render failed for {text[:40]!r}: {exc}")

    def run_shape_warm() -> None:
        warm_state["shape"] = False
        if parked["on"]:
            return
        t0 = time.time()
        try:
            E["cur"].generate(SHAPE_WARM_TEXT, {"temperature": 0.5})
            _log(evt, "info", f"shape warm-up in {(time.time()-t0)*1000:.0f} ms (reply-length render, discarded)")
        except Exception as exc:
            _log(evt, "warning", f"shape warm-up failed: {exc}")
        if hasattr(E["cur"], "check_t3_fast"):
            E["cur"].check_t3_fast()                 # A4 O2: one stock-vs-fast comparison per run, at idle

    while True:
        if swap["thread"] is not None and swap["result"] is not None:
            finish_swap()
        if queue or warm_state["shape"] == "due" or (pre_state["items"] and warm_state["msg"] is None and not parked["on"]):
            wait = 0.0
        elif warm_state["msg"] is not None:
            wait = max(0.0, warm_state["due"] - time.time())
        else:
            wait = None
        if swap["thread"] is not None:              # poll while a background load runs
            wait = 0.2 if wait is None else min(wait, 0.2)
        if not drain(wait):
            break
        if not queue:
            if warm_state["msg"] is not None and time.time() >= warm_state["due"]:
                m, warm_state["msg"] = warm_state["msg"], None
                run_warm(m)
            elif warm_state["shape"] == "due":
                run_shape_warm()                     # only when nothing is queued: speech always goes first
            elif pre_state["items"] and warm_state["msg"] is None and not parked["on"]:
                run_prerender()                      # A7 fillers: one per idle pass
            continue
        turn, seq, text, params = queue.popleft()
        if warm_state["shape"]:
            warm_state["shape"] = False              # a real reply got there first and warmed the same paths
        if turn in cancelled:
            evt.send(("skipped", turn, seq))
            continue
        t0 = time.time()
        try:
            ensure_unparked()        # O4 #8: a CUDA OOM while unparking used to kill the worker
            eng = E["cur"]
            wav = eng.generate(text, params, timed=(seq == 0)) if seq == 0 else eng.generate(text, params)
            if seq == 0:
                lo, hi = A.trim_bounds(wav, eng.sr, lead_keep_ms=first_lead_ms)
                raw = wav
                wav, padded = A.ensure_lead(wav[lo:hi], eng.sr, first_lead_ms)
                _clause0_debug(raw, eng.sr, turn, text, lo, hi, padded)
            else:
                wav = A.trim_silence(wav, eng.sr)
            wav = A.edge_fade(wav, eng.sr, fade_ms)
            pcm = A.f32_to_i16(wav).tobytes()
            gen_ms = (time.time() - t0) * 1000.0
            if turn in cancelled:
                evt.send(("skipped", turn, seq))
                continue
            evt.send(("audio", turn, seq, pcm, gen_ms, wav.size / eng.sr))
            evt.send(("done", turn, seq))
        except Exception as exc:
            evt.send(("error", turn, seq, f"{exc}"[:300]))
            evt.send(("done", turn, seq))
