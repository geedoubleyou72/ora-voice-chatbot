# Known issues / unverified

Status legend: UNVERIFIED = never run on the target machine; PARTIAL = built
but not to the standard yet.

- **UNVERIFIED — whole v2 on Windows/RTX 5080.** All verification so far is
  headless (`tests/test_core.py`, 58 checks) with fake engines. First real
  run is M4.
- **UNVERIFIED — Chatterbox Turbo dependency swap** (`transformers 5.2.0`,
  `librosa 0.11.0`, `safetensors 0.5.3`, `pyloudnorm`). preflight is the gate.
- **UNVERIFIED — Turbo latency on the 5080.** Vendor: 75 ms TTFA, ~6× RT.
  Kill criterion in PLAN.md if > 600 ms / rtf > 0.5.
- **UNVERIFIED — designed shell against the real server.** Rendered only in
  demo mode (`?demo=1`) with fallback fonts; console clean. First real-server
  render is M4.
- **PARTIAL — launch shows a console window** (run.bat). The splash-driven,
  console-free launcher is part of M3.
- **Generation cancel is per-clause**: a barge-in stops playback in ~40 ms
  but the worker finishes the clause it is rendering (≤ ~0.5 s at Turbo
  speed) before it sees the cancel. Its output is discarded.
- Windows `multiprocessing` spawn re-imports `ora` in the worker; the worker
  never imports `app.py`, so uvicorn/FastAPI are not loaded twice.

- Watchdog: Windows (WDDM) nvidia-smi often reports no per-process VRAM — the Voice VRAM line then stays hidden and only RAM/handles/GPU-free drive decisions.
- Speaker gate: thresholds are tuned from ECAPA norms, not yet from Grant's real scores — first run's `speaker.jsonl` sets the real bar.
- Speaker gate adds one ECAPA pass (~tens of ms, unmeasured) before Whisper on every utterance.

- FIXED 2026-09-22 (grace + alive check): Every session ends with `TTS: worker exited unexpectedly (code None)` + a respawn: closing the console kills the worker first and the reader treats it as a crash. Harmless (parent dies right after) but wastes a spawn; fix = skip restart during shutdown. (2026-09-22)
- IN PROGRESS 2026-09-22 (watermarker→GPU, librosa pre-warm, first-render breakdown logged; confirm on next run): First generate in every fresh TTS worker costs ~15 s (warm 14.8 s / 16.3 s at boot with conds cached; 9.6 s after a classic restart). The voice-cache fix removed conditioning but the JIT cost moved to first generate — boot still ~27 s. Suspect: librosa/numba in chatterbox's output watermarker. Needs the chatterbox source in the real venv to confirm. (2026-09-22)
- MITIGATED 2026-09-22 (trust window): Speaker gate rejected 3 short clips (0.7–0.9 s, scores 0.19–0.30 vs bar 0.33) at 20:49:38–47 right after a voice switch — looks like "stopped responding". Rail shows "ignored — not your voice". Bar needs tuning from more real scores. (2026-09-22)
