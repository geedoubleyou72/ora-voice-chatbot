"""A15 M2 — voice engine bench: classic vs Turbo vs Nano on Grant's voice.

Run with ORA CLOSED (it needs the GPU to itself):  tools\\tts_bench.bat

Uses a vendored copy of chatterbox master @5de7a54 (tools/vendor/) for this
process only, so ChatterboxNano can load; ORA's installed 0.1.7 is untouched.
Nano's weights download from Hugging Face on the first run (~1 GB).

For each engine: load time, peak VRAM, render time + real-time factor per line
(8 typical ORA lines, short ones first — a short line's render time is what
you wait for before ORA's first word). Every render is saved to
logs/tts_bench/<engine>_<n>.wav; classic also gets <n>_trim.wav with the A15
end-of-clause trim, so the fix can be heard side by side.

Output: console + logs/tts_bench.txt
"""
from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "tools" / "vendor" / "chatterbox_5de7a54"
OUT = ROOT / "logs" / "tts_bench"
REPORT = ROOT / "logs" / "tts_bench.txt"

LINES = [
    "Riley.",
    "Sure, I can do that.",
    "It's going. Just chilling with the dogs.",
    "That's a skull mug with something in it.",
    "Your friend is Riley, and their birthday is September ninth.",
    "Rayleigh scattering. Air scatters blue light far more than red, so the whole sky looks blue.",
    "The rack is fifty pounds, maybe sixty, and it fits against the back wall of the shop.",
    "Here's the short version: unplug it for thirty seconds, plug it back in, and give it two minutes to come back up.",
]

_out: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    _out.append(msg)


def voice_settings() -> dict:
    sys.path.insert(1, str(ROOT))
    from ora import settings, config                       # ORA's own settings.json + voice path fix-ups
    settings.load()
    return {"wav": config.TTS_VOICE_WAV, "exaggeration": float(config.TTS_EXAGGERATION),
            "cfg_weight": float(config.TTS_CFG_WEIGHT), "temperature": float(config.TTS_TEMPERATURE)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="classic,turbo,nano")
    ap.add_argument("--repeat", type=int, default=2, help="renders per line (the median is reported)")
    args = ap.parse_args()

    sys.path.insert(0, str(VENDOR))                         # this process only — before torch/chatterbox import
    import numpy as np
    import soundfile as sf
    import torch
    import chatterbox
    if not str(Path(chatterbox.__file__).resolve()).startswith(str(VENDOR.resolve())):
        say(f"!! chatterbox imported from {chatterbox.__file__}, not the vendored copy — stopping")
        return 2
    from chatterbox.tts import ChatterboxTTS
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    if not torch.cuda.is_available():
        say("!! CUDA not available — the bench needs the GPU")
        return 2
    vs = voice_settings()
    if not vs["wav"] or not Path(vs["wav"]).exists():
        say(f"!! voice clip not found: {vs['wav']!r} (Tune › Voice)")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"A15 voice bench — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"GPU {torch.cuda.get_device_name(0)} · torch {torch.__version__} · chatterbox master @5de7a54 (vendored)")
    say(f"voice: {Path(vs['wav']).name} · exaggeration {vs['exaggeration']} · cfg {vs['cfg_weight']} · temperature {vs['temperature']}")
    free0 = torch.cuda.mem_get_info(0)[0] / 2**30
    say(f"free VRAM at start: {free0:.1f} GB (close ORA and LM Studio's model for a fair number)")
    say()

    summary = []
    for name in [e.strip() for e in args.engines.split(",") if e.strip()]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        try:
            if name == "classic":
                m = ChatterboxTTS.from_pretrained(device="cuda")
                m.prepare_conditionals(vs["wav"], exaggeration=vs["exaggeration"])
                params = {"exaggeration": vs["exaggeration"], "cfg_weight": vs["cfg_weight"], "temperature": vs["temperature"]}
            else:
                m = ChatterboxTurboTTS.from_pretrained(device="cuda", nano=(name == "nano"))
                m.prepare_conditionals(vs["wav"])
                params = {"temperature": vs["temperature"]}
        except Exception as exc:
            say(f"[{name}] load failed: {type(exc).__name__}: {str(exc)[:300]}")
            summary.append((name, None))
            continue
        load_s = time.perf_counter() - t0
        m.generate("Warming up the voice.", **params)          # first-render cost off the numbers
        torch.cuda.synchronize()
        say(f"[{name}] loaded in {load_s:.1f} s")
        renders, short_ms, rtfs = [], [], []
        for i, line in enumerate(LINES, 1):
            times, wav = [], None
            for _ in range(max(1, args.repeat)):
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                out = m.generate(line, **params)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t1) * 1000.0)
                wav = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
            ms = statistics.median(times)
            audio_s = len(wav) / m.sr
            rtf = (ms / 1000.0) / audio_s if audio_s else float("nan")
            sf.write(str(OUT / f"{name}_{i}.wav"), wav, m.sr)
            if name == "classic" and len(wav) > 960:
                sf.write(str(OUT / f"{name}_{i}_trim.wav"), wav[:-960], m.sr)     # A15: the last token's 40 ms gone
            say(f"  {i}. {ms:7.0f} ms · {audio_s:5.2f} s audio · rtf {rtf:.2f} · {line[:60]}")
            renders.append(ms)
            rtfs.append(rtf)
            if len(line) <= 40:
                short_ms.append(ms)
        peak = torch.cuda.max_memory_allocated(0) / 2**30
        row = {"load_s": load_s, "short_ms": statistics.median(short_ms), "rtf": statistics.median(rtfs), "peak_gb": peak}
        say(f"  → short-line render (first-word wait) median {row['short_ms']:.0f} ms · rtf median {row['rtf']:.2f} · "
            f"peak VRAM {peak:.1f} GB")
        say()
        summary.append((name, row))
        del m
        gc.collect()
        torch.cuda.empty_cache()

    say("summary")
    say(f"  {'engine':8} {'load':>7} {'first-word wait':>16} {'rtf':>6} {'peak VRAM':>10}")
    for name, row in summary:
        if row is None:
            say(f"  {name:8} failed to load")
        else:
            say(f"  {name:8} {row['load_s']:6.1f}s {row['short_ms']:13.0f} ms {row['rtf']:6.2f} {row['peak_gb']:8.1f} GB")
    say()
    say(f"listen: {OUT}  (classic_N_trim.wav = with the A15 end-of-clause trim)")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(_out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
