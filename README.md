# ORA Chatterbox

ORA is a local voice chatbot for Windows. You talk, a local LLM answers, and Chatterbox Turbo speaks the reply. It is a work in progress and my personal project, so expect rough edges.

```
mic > Silero VAD > faster-whisper > LM Studio or Ollama > Chatterbox Turbo > speakers
```

## Stack (from the code)

- Server: Python, FastAPI, uvicorn, websockets. Browser UI served at http://127.0.0.1:8008 (static HTML, CSS, JS, audio worklets).
- Speech to text: faster-whisper, with Silero VAD and a Smart Turn end-of-turn model (the ONNX model is not in this repo).
- Text to speech: Chatterbox Turbo, run in a separate worker process. A copy of the Chatterbox source (MIT, Resemble AI) is vendored under `tools/vendor/` for benchmarking and tests.
- LLM: any OpenAI-compatible server such as LM Studio (default `http://localhost:1234/v1`), or Ollama.
- Optional extras present in `ora/`: persistent memory and recall, a speaker-verification gate, vision (camera and screen), ComfyUI image generation, and an optional hand-off to the Anthropic API.
- Target hardware: Windows with an NVIDIA GPU (developed on an RTX 5080, 16 GB VRAM; the CUDA 12.8 PyTorch build is needed for 50-series cards).

## Install

1. Install LM Studio, load a model of roughly 8B parameters at Q4, start the server in the Developer tab.
2. Run `setup.bat`. It builds a virtual environment, installs the cu128 PyTorch build, the requirements and `chatterbox-tts` (without its torch pin), then runs a preflight check.

## Run

`run.bat` checks the environment, starts the server and opens the browser. Click Start listening and allow the microphone. `Esc` stops speech. You can also type instead of talking.

Settings are written to `settings.json` on first run (it is git-ignored). Voice cloning uses any 16-bit `.wav` of 7 to 20 s of clean speech placed in `voices/` (not included).

## Secrets

No keys are stored in this repo. If you enable the Anthropic hand-off, the key is stored in Windows Credential Manager under `ORA/anthropic`. `HF_TOKEN` is only read from the environment if set (see `.env.example`).

## Tests

Test scripts are in `tests/` (plain Python scripts). Some tests that used personal memory fixtures were left out of this public copy. Fixtures that remain (for example in `tests/test_a16.py`) use fictional names and dates.

## Status

Work in progress. Not packaged, Windows only, and tested on one machine. `CHANGELOG.md` and `KNOWN_ISSUES.md` describe the history and open problems.

## License

MIT, see `LICENSE`. Vendored Chatterbox code keeps its own license in `tools/vendor/chatterbox_5de7a54/LICENSE`.