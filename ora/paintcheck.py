"""
`python -m ora --paint "a red fox in the snow"` — A8 bench check without the
voice: rewrite with the live brain, unload it (Ollama or LM Studio — A18), start ComfyUI if needed,
paint, free, reload. Prints each step and the image path; writes the same
`image done` line + images.jsonl row the app does. ORA must NOT be running.
"""
from __future__ import annotations

import asyncio
import time


class _NoVoice:
    async def park(self, on=True, timeout=60.0):
        return {"ok": False, "error": "no voice in a bench check"}


async def _run(text: str) -> int:
    from . import log as logmod, imagegen as G
    from .comfy import ComfyClient
    from . import settings
    from .llm import Brain
    logmod.setup()
    try:
        settings.load()
    except Exception:
        pass
    intent = G.parse(text) or G.Intent("t2i", text.strip(), G.aspect_of(text))
    if intent.kind == "edit":
        print("bench check paints new images only — say 'make an image of …'")
        return 2
    llm, comfy = Brain(), ComfyClient()
    st = (await llm.start(why="paint check")).get("probe") or {}
    print(f"{llm.name()}: {'loaded ' + ', '.join(st.get('loaded') or []) if st.get('ok') else 'not answering — rewrite skipped'}")
    t0 = time.time()

    def status(ev):
        s = ev.get("stage")
        if s == "painting" and "step" in ev and ev.get("steps"):
            print(f"\r  painting {ev['step']}/{ev['steps']}   ", end="", flush=True)
        elif s == "painting" and "elapsed" in ev:
            print(f"\r  painting… {ev['elapsed']:.0f}s   ", end="", flush=True)
        elif s not in ("done", "failed"):
            print(f"\n[{time.time() - t0:5.1f}s] {s}", flush=True)

    res = await G.paint(intent, llm=llm, tts=_NoVoice(), comfy=comfy, on_status=status)
    print()
    if res["ok"]:
        print(f"OK  {res['width']}x{res['height']}  total {res['seconds']} s  (ComfyUI {res.get('comfy_s')} s, "
              f"rewrite {res['rewrite_ms'] / 1000:.1f} s, hand-off {res['handoff_out_ms'] / 1000:.1f} / {res['handoff_back_ms'] / 1000:.1f} s)")
        print(f"    {res['file']}")
        print(f"    prompt: {res['prompt'][:300]}{'…' if len(res['prompt']) > 300 else ''}")
    else:
        print(f"FAILED after {res['seconds']} s: {res.get('error')}")
    for n in res.get("notes", []):
        print(f"    note: {n}")
    if comfy.proc is not None:
        print("    ComfyUI was started for this check — stopping it.")
        comfy.stop_if_ours()
    await comfy.aclose()
    await llm.aclose()
    logmod.shutdown()
    return 0 if res["ok"] else 1


def main(argv: list[str]) -> int:
    i = argv.index("--paint")
    text = " ".join(argv[i + 1:]).strip() or "make an image of a red fox standing in fresh snow at dawn"
    return asyncio.run(_run(text))
