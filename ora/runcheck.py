"""
Fast launch check, run by run.bat every time (~0.2 s). Uses module-spec
lookups, not imports, so torch's multi-second import is never paid here.

Exit 0 = go. Exit 1 = stop and point at setup.bat. The brain's server (Ollama by
default, A18; or LM Studio) being down is a warning only — ORA starts Ollama itself
at launch, and picks LM Studio up when it appears.
"""
from __future__ import annotations

import importlib.util
import sys

from .preflight import STAMP_VERSION, stamp_path

REQUIRED = ["fastapi", "uvicorn", "websockets", "httpx", "numpy", "faster_whisper",
            "silero_vad", "torch", "chatterbox", "librosa", "transformers"]


def main() -> int:
    stamp = stamp_path()
    if not stamp.exists():
        print(f"  no setup stamp at {stamp} — run setup.bat first")
        return 1
    try:
        kv = dict(l.split("=", 1) for l in stamp.read_text().splitlines() if "=" in l)
    except Exception:
        kv = {}
    if kv.get("version") != STAMP_VERSION:
        print(f"  setup stamp is from an older layout ({kv.get('version')}) — run setup.bat")
        return 1
    missing = [m for m in REQUIRED if importlib.util.find_spec(m) is None]
    if missing:
        print(f"  missing packages: {', '.join(missing)} — run setup.bat")
        return 1
    print(f"  environment ok ({kv.get('device', '?')}, torch {kv.get('torch', '?')})")

    try:
        from . import config, settings
        settings.load()                                  # the brain backend + URLs he picked in Tune
    except Exception:
        from . import config
    if str(getattr(config, "LLM_BACKEND", "ollama")).lower() == "ollama":
        try:
            from . import ollama
            for lvl, line in ollama.status_lines(ollama.quick_status(1.5)):
                print(("  WARNING: " if lvl == "warn" else "  ") + line)
        except Exception as exc:
            print(f"  Ollama: check failed ({str(exc)[:80] or type(exc).__name__}) — ORA retries at launch")
        return 0
    try:
        import re
        import httpx
        root = config.LLM_BASE_URL.rstrip("/")
        root = root[:-3] if root.endswith("/v1") else root
        loaded = []
        try:
            r = httpx.get(f"{root}/api/v0/models", timeout=2.0)
            loaded = [m.get("id") for m in r.json().get("data", []) if m.get("state") == "loaded" and m.get("type", "llm") in ("llm", "vlm")]
        except Exception:
            pass
        if loaded:
            print(f"  LM Studio: loaded {', '.join(loaded)}")
            for mid in loaded:
                m = re.search(r"(\d{2,3})b", mid, re.I)
                if m and int(m.group(1)) >= 12:
                    print(f"  WARNING: {mid} is a {m.group(1)}B model — too big to share a 16 GB card with the voice. Use an ~8B Q4.")
        else:
            r = httpx.get(config.LLM_BASE_URL + "/models", timeout=2.0)
            ids = [m.get("id") for m in r.json().get("data", [])]
            print("  LM Studio: reachable, NO model loaded — ORA loads its pick when you switch to it"
                  + (f" ({len(ids)} downloaded)" if ids else ""))
    except Exception:
        print("  LM Studio: not answering yet (start its server; ORA will connect when it's up)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
