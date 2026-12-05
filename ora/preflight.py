"""
One-time install verification, run by setup.bat after the packages land.

  1. import every module the server imports (the transitive ones too)
  2. prove torch can launch a kernel on THIS GPU (is_available() lies on
     cards newer than the wheel)
  3. download + load Whisper, Silero and Chatterbox once, so the first real
     launch pays nothing
  4. check the brain's server — Ollama or LM Studio, per settings (warning only)

Writes <venv>/.ora-setup-ok only if everything passed. run.bat refuses to
start without that stamp.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
import traceback
from pathlib import Path

REQUIRED = [
    "fastapi", "uvicorn", "websockets", "httpx", "numpy",
    "faster_whisper", "silero_vad", "torch", "torchaudio",
    "chatterbox", "chatterbox.tts_turbo", "librosa", "transformers", "diffusers",
    "conformer", "safetensors", "omegaconf", "pyloudnorm", "perth", "s3tokenizer",
    "speechbrain", "speechbrain.inference.speaker",
]

STAMP_VERSION = "v2-turbo-2"   # -2: speechbrain (A3)


def stamp_path() -> Path:
    return Path(sys.prefix) / ".ora-setup-ok"


def _ok(m):   print(f"  ok    {m}")
def _warn(m): print(f"  WARN  {m}")
def _fail(m): print(f"  FAIL  {m}")


def check_imports() -> bool:
    print("[1/4] imports")
    good = True
    for name in REQUIRED:
        try:
            importlib.import_module(name)
            _ok(name)
        except Exception as exc:
            _fail(f"{name}: {exc}")
            good = False
    return good


def check_device() -> str | None:
    print("[2/4] GPU")
    import torch
    if not torch.cuda.is_available():
        if torch.version.cuda is None:
            _fail("this torch is the CPU wheel. Fix: pip uninstall -y torch torchaudio && "
                  "pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128")
            return None
        _warn("CUDA not available (driver?). Whisper on CPU is survivable; Chatterbox on CPU is not.")
        return "cpu"
    name = torch.cuda.get_device_name(0)
    cap = "sm_{}{}".format(*torch.cuda.get_device_capability())
    arches = list(torch.cuda.get_arch_list())
    if cap not in arches:
        _fail(f"torch has no kernels for {cap} ({name}); arch list {arches}. Install the cu128 build.")
        return None
    try:
        t = torch.tensor([2.0], device="cuda")
        v = float((t * t).sum().item())
        assert v == 4.0
    except Exception as exc:
        _fail(f"kernel launch failed on {name}: {exc}")
        return None
    free, total = torch.cuda.mem_get_info(0)
    _ok(f"{name} {cap} — kernel launch verified, {free/2**30:.1f}/{total/2**30:.1f} GB free")
    return "cuda"


def check_models(device: str) -> bool:
    print("[3/4] model weights (downloads on first run)")
    good = True
    t0 = time.time()
    try:
        from silero_vad import load_silero_vad
        load_silero_vad()
        _ok(f"silero-vad ({time.time()-t0:.1f}s)")
    except Exception as exc:
        _fail(f"silero-vad: {exc}")
        good = False

    t0 = time.time()
    try:
        from faster_whisper import WhisperModel
        import numpy as np
        m = WhisperModel(os.environ.get("ORA_WHISPER_MODEL", "base.en"), device=device,
                         compute_type="float16" if device == "cuda" else "int8")
        list(m.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])
        _ok(f"faster-whisper base.en on {device} ({time.time()-t0:.1f}s)")
        del m
    except Exception as exc:
        _fail(f"faster-whisper: {exc}")
        good = False

    t0 = time.time()
    try:
        import torch
        from chatterbox.tts_turbo import ChatterboxTurboTTS
        m = ChatterboxTurboTTS.from_pretrained(device=device)
        with torch.inference_mode():
            wav = m.generate("Preflight check.")
        n = int(wav.reshape(-1).shape[0])
        _ok(f"chatterbox-turbo on {device}: generated {n/m.sr:.2f}s in {time.time()-t0:.1f}s incl. load")
        del m
    except Exception as exc:
        _fail(f"chatterbox-turbo: {exc}")
        traceback.print_exc(limit=3)
        good = False

    t0 = time.time()
    try:
        import numpy as np
        from .speaker import Speaker
        s = Speaker()
        s._load_sync()
        e = s._embed_sync(np.random.default_rng(0).normal(scale=0.05, size=16000).astype(np.float32))
        _ok(f"speaker match (ECAPA) on {s.device}: {e.shape[0]}-d voiceprint in {time.time()-t0:.1f}s incl. load")
        del s
    except Exception as exc:
        _fail(f"speaker match (speechbrain ECAPA): {exc}")
        traceback.print_exc(limit=3)
        good = False

    t0 = time.time()
    try:                                     # A10 recall embedder — optional: keyword search works without it
        from .embed import Embedder
        e = Embedder()
        if not e.load():
            raise RuntimeError(e.failed)
        v = e.encode_one("preflight check", query=True)
        _ok(f"memory embedder {e.model_name} on {e.device}: {v.shape[0]}-d in {time.time()-t0:.1f}s incl. load")
        del e
    except Exception as exc:
        _warn(f"memory embedder: {exc} — recall will use keyword search only")
    return good


def check_llm() -> None:
    """A18 R2: checks whichever brain server Tune › Brain › Backend names (warning only)."""
    try:
        from . import config, settings
        settings.load()
    except Exception:
        from . import config
    if str(getattr(config, "LLM_BACKEND", "ollama")).lower() == "ollama":
        print("[4/4] Ollama (the brain)")
        try:
            from . import ollama
            st = ollama.quick_status(2.5)
            if not st.get("ok") and ollama.find_exe() is not None:
                _ok(f"not running now — ORA starts {ollama.find_exe()} at launch")
                return
            for lvl, line in ollama.status_lines(st):
                (_ok if lvl == "ok" else _warn)(line)
        except Exception as exc:
            _warn(f"check failed: {exc}")
        return
    print("[4/4] LM Studio (the brain)")
    import httpx
    url = os.environ.get("ORA_LLM_BASE_URL", getattr(config, "LLM_BASE_URL", "http://localhost:1234/v1"))
    try:
        r = httpx.get(url + "/models", timeout=2.5)
        ids = [m.get("id") for m in r.json().get("data", [])]
        if ids:
            _ok(f"reachable, loaded: {', '.join(ids[:3])}")
        else:
            _warn("reachable but no model loaded — load one in LM Studio before talking")
    except Exception:
        _warn(f"not answering at {url} — start LM Studio's server (Developer tab) before run.bat")


def write_stamp(device: str) -> None:
    import torch
    lines = [f"version={STAMP_VERSION}", f"python={sys.version.split()[0]}",
             f"torch={torch.__version__}", f"device={device}",
             f"stamped={time.strftime('%Y-%m-%d %H:%M:%S')}"]
    stamp_path().write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    print(f"ORA preflight — {sys.executable}")
    stamp_path().unlink(missing_ok=True)
    if not check_imports():
        print("\nFAILED: imports. Run setup.bat again and read the pip log in logs/install/.")
        return 1
    device = check_device()
    if device is None:
        print("\nFAILED: GPU/torch. See the fix line above.")
        return 1
    if not check_models(device):
        print("\nFAILED: a model could not load. Check the network (first download) or the error above.")
        return 1
    check_llm()
    write_stamp(device)
    print(f"\nPREFLIGHT PASSED — stamp written to {stamp_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
