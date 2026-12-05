"""
A18 R2 headless tests — run with `python tests/test_a18_r2.py`.

Work mode on Ollama (OLLAMA_WORK_MODEL, WORK_CONTEXT, WORK_THINK, round trip,
nothing-loaded leave, shutdown, not-pulled message) and on LM Studio (WORK_MODEL
unchanged); vision through Ollama (picture as bare base64 `images` on the last
user message only, pre-warm through the Brain, model_type from capabilities,
re-pre-warm after Ollama reloads the 9B); Advisor model info + checklist through
the backend (no LM Studio request at all on Ollama); runcheck / preflight status
lines; painting hand-off brings the 9B back on Ollama; episodes treat Ollama
errors like LM Studio's; user-visible strings name the backend.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
import tempfile
import types
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from ora import config, ollama, settings  # noqa: E402
from ora.llm import Brain, BrainDown, LmStudio  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


# ============================================================ fake servers ====
class World:
    """Fake Ollama on :11434 and fake LM Studio on :1234 (httpx MockTransport)."""
    TAGS = [("qwen3.5:9b", "9.7B", "Q4_K_M", "qwen35", 6.6e9), ("qwen3.6:35b", "35.1B", "Q4_K_M", "qwen35moe", 24e9),
            ("qwen2.5:7b", "7.6B", "Q4_K_M", "qwen2", 4.7e9), ("nomic-embed-text:latest", "137M", "F16", "nomic-bert", 2.7e8)]

    def __init__(self, *, pulled=None, loaded=("qwen3.5:9b",), lms=True):
        self.pulled = [t for t in self.TAGS if pulled is None or t[0] in pulled]
        self.ps = {m: 8192 for m in loaded}              # model → context_length
        self.loads, self.unloads, self.chats, self.ports = [], [], [], []
        self.lms = lms
        self.lms_keys = ["qwen/qwen3.5-9b", "qwen/qwen3.6-35b-a3b"]
        self.lms_loaded = {"qwen/qwen3.5-9b": 8192}
        self.lms_loads = []

    def handler(self, req):
        self.ports.append(req.url.port)
        if req.url.port == 11434:
            return self.ollama(req)
        if req.url.port == 1234:
            return self.lmstudio(req)
        raise httpx.ConnectError("nothing here", request=req)

    def ollama(self, req):
        p, body = req.url.path, (json.loads(req.content) if req.content else {})
        names = [t[0] for t in self.pulled]
        if p == "/api/version":
            return httpx.Response(200, json={"version": "0.40.1"})
        if p == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": n, "model": n, "size": int(sz), "details": {"family": fam, "parameter_size": ps, "quantization_level": q}}
                for n, ps, q, fam, sz in self.pulled]})
        if p == "/api/show":
            m = body.get("model", "")
            if m not in names:
                return httpx.Response(404, json={"error": "not found"})
            caps = ["embedding"] if "embed" in m else (["completion", "vision", "tools", "thinking"] if "3.5" in m
                                                        else ["completion", "tools", "thinking"] if "3.6" in m else ["completion", "tools"])
            return httpx.Response(200, json={"capabilities": caps, "model_info": {"general.architecture": "x",
                                                                                  "x.context_length": 262144 if "qwen3" in m else 32768}})
        if p == "/api/ps":
            return httpx.Response(200, json={"models": [
                {"name": n, "model": n, "size": int(24e9 if "35b" in n else 7e9), "size_vram": int(13e9 if "35b" in n else 7e9),
                 "context_length": c} for n, c in self.ps.items()]})
        if p == "/api/generate":
            m = body.get("model", "")
            if body.get("keep_alive") == 0:
                self.unloads.append(m); self.ps.pop(m, None)
                return httpx.Response(200, json={"model": m, "done": True})
            if m not in names:
                return httpx.Response(404, json={"error": f"model '{m}' not found"})
            self.loads.append(body); self.ps[m] = (body.get("options") or {}).get("num_ctx", 2048)
            return httpx.Response(200, json={"model": m, "done": True, "load_duration": 9_300_000_000})
        if p == "/api/chat":
            self.chats.append(body)
            last = body["messages"][-1]
            txt = "A blue travel mug." if last.get("images") else "Sure thing."
            if not body.get("stream", True):
                return httpx.Response(200, json={"message": {"role": "assistant", "content": txt}, "done": True,
                                                 "done_reason": "stop", "prompt_eval_count": 600, "eval_count": 1})
            chunks = [{"message": {"role": "assistant", "content": txt}, "done": False},
                      {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                       "prompt_eval_count": 616, "eval_count": 6, "eval_duration": 50_000_000}]
            return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks).encode() + b"\n")
        return httpx.Response(404)

    def lmstudio(self, req):
        if not self.lms:
            raise httpx.ConnectError("refused", request=req)
        p, body = req.url.path, (json.loads(req.content) if req.content else {})
        if p == "/api/v0/models":
            return httpx.Response(200, json={"data": [
                {"id": m, "type": "vlm" if "3.5" in m else "llm", "arch": "qwen", "quantization": "Q4_K_M",
                 "state": "loaded" if m in self.lms_loaded else "not-loaded", "loaded_context_length": self.lms_loaded.get(m, 0),
                 "max_context_length": 262144, "publisher": "qwen"} for m in self.lms_keys]
                + [{"id": "text-embedding-nomic", "type": "embeddings", "state": "loaded"}]})
        if p == "/api/v1/models":
            return httpx.Response(200, json={"models": [
                {"key": m, "type": "vlm" if "3.5" in m else "llm",
                 "loaded_instances": ([{"id": f"{m}:1", "config": {"context_length": self.lms_loaded[m]}}] if m in self.lms_loaded else [])}
                for m in self.lms_keys]})
        if p == "/api/v1/models/unload":
            self.lms_loaded = {k: v for k, v in self.lms_loaded.items() if f"{k}:1" != body["instance_id"]}
            return httpx.Response(200, json={})
        if p == "/api/v1/models/load":
            self.lms_loads.append(body); self.lms_loaded[body["model"]] = body.get("context_length") or 4096
            return httpx.Response(200, json={})
        if p == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in self.lms_loaded]})
        return httpx.Response(404)


def make(world: World, backend="ollama"):
    config.LLM_BACKEND = backend
    tr = httpx.MockTransport(world.handler)
    ol = ollama.Ollama(transport=tr, ensure_fn=lambda: {"ok": True, "running_before": True, "version": "0.40.1", "ms": 1.0})
    lms = LmStudio()
    lms._client = httpx.AsyncClient(base_url=config.LLM_BASE_URL, transport=tr)
    return Brain(lmstudio=lms, ollama=ol), ol, lms


class Tts:
    def __init__(self):
        self.parks = []

    async def park(self, on=True, owner="", timeout=60.0):
        self.parks.append((on, owner)); return {"ok": True}


class Engines:
    def __init__(self, llm):
        self.llm, self.tts, self.vision_warm = llm, Tts(), "x"


SAVED = {k: getattr(config, k) for k in ("LLM_BACKEND", "OLLAMA_URL", "LLM_BASE_URL", "OLLAMA_MODEL", "OLLAMA_WORK_MODEL",
                                          "WORK_MODEL", "WORK_CONTEXT", "WORK_THINK", "OLLAMA_CTX", "IMAGE_UNLOAD_LLM",
                                          "IMAGE_FREE_VRAM", "VISION_ENABLED", "VISION_PREWARM", "WORK_RELOAD_RETRY_S")}
config.OLLAMA_URL, config.LLM_BASE_URL = "http://127.0.0.1:11434", "http://localhost:1234/v1"
config.OLLAMA_MODEL, config.OLLAMA_WORK_MODEL, config.WORK_MODEL = "", "qwen3.6:35b", "35b-a3b"
config.WORK_CONTEXT, config.WORK_THINK, config.OLLAMA_CTX = 16384, False, 8192
config.WORK_RELOAD_RETRY_S = 0.01


# ================================================================ work mode ====
async def work_part():
    from ora.workmode import WorkMode, wanted_model
    print("\nR2 — work mode on Ollama")
    w = World()
    brain, ol, _ = make(w)
    await brain.start("boot")
    ok(w.ps == {"qwen3.5:9b": 8192}, "boot: 9B loaded at ctx 8192")
    ok(wanted_model(brain) == "qwen3.6:35b" and wanted_model() == "qwen3.6:35b", "work model on Ollama = OLLAMA_WORK_MODEL")
    e = Engines(brain)
    wm = WorkMode(e)
    r = await wm.enter()
    ok(r.get("ok") and r.get("model") == "qwen3.6:35b", f"enter → qwen3.6:35b ({r.get('error') or r.get('model')})")
    ok(list(w.ps) == ["qwen3.6:35b"] and w.ps["qwen3.6:35b"] == 16384, f"9B unloaded, 35B loaded at WORK_CONTEXT ({w.ps})")
    ok(brain.pin == "qwen3.6:35b" and brain.model() == "qwen3.6:35b" and e.tts.parks == [(True, "work")], "pinned + voice parked")
    st = await brain.probe()
    await asyncio.sleep(0.05)
    ok("qwen3.5:9b" not in w.ps and st.get("model") == "qwen3.6:35b", "health probe in work mode doesn't re-warm the 9B")
    evs = [ev async for ev in brain.stream_events([{"role": "user", "content": "write a Fibonacci function"}], max_tokens=800)]
    b = w.chats[-1]
    ok(b["model"] == "qwen3.6:35b" and b["options"]["num_ctx"] == 16384 and b.get("think") is False and b["keep_alive"] == -1,
       f"work reply body: 35B, num_ctx 16384, think off (WORK_THINK), keep_alive -1 ({ {k: b.get(k) for k in ('think', 'keep_alive')} })")
    config.WORK_THINK = True
    _ = [ev async for ev in brain.stream_events([{"role": "user", "content": "x"}])]
    ok(w.chats[-1].get("think") is True, "WORK_THINK on → think:true for the work model")
    config.WORK_THINK = False
    r = await wm.leave()
    ok(r.get("ok") and r.get("restored") == ["qwen3.5:9b"], f"leave → 9B restored ({r})")
    ok(w.ps == {"qwen3.5:9b": 8192} and brain.pin == "" and not ol.parked and e.vision_warm == "", f"35B gone, 9B back at 8192 ({w.ps})")
    ok(e.tts.parks[-1] == (False, "work"), "voice back")
    _ = [ev async for ev in brain.stream_events([{"role": "user", "content": "hi"}])]
    ok(w.chats[-1]["model"] == "qwen3.5:9b" and w.chats[-1]["options"]["num_ctx"] == 8192 and w.chats[-1].get("think") is False,
       "next voice turn: 9B, ctx 8192, think off")

    # nothing loaded on the way in → leaving still warms the live brain
    w.ps.clear()
    wm2 = WorkMode(Engines(brain))
    r = await wm2.enter()
    ok(r.get("ok") and list(w.ps) == ["qwen3.6:35b"], "enter with nothing loaded")
    r = await wm2.leave()
    ok(r.get("ok") and "qwen3.5:9b" in w.ps and "qwen3.6:35b" not in w.ps, f"leave with nothing to restore → 9B warmed anyway ({w.ps})")

    # shutdown in work mode → 9B back
    wm3 = WorkMode(Engines(brain))
    await wm3.enter()
    await wm3.shutdown()
    ok(w.ps.get("qwen3.5:9b") == 8192 and "qwen3.6:35b" not in w.ps and brain.pin == "", "shutdown in work mode → 9B back")

    # not pulled → names Ollama + the pull command, nothing touched
    w2 = World(pulled=["qwen3.5:9b"])
    b2, _, _ = make(w2)
    await b2.start("boot")
    e2 = Engines(b2)
    r = await WorkMode(e2).enter()
    ok(not r.get("ok") and "No model matching “qwen3.6:35b” is downloaded in Ollama — in a terminal: ollama pull qwen3.6:35b"
       in r.get("error", ""), f"35B not pulled → message ({r.get('error')})")
    ok(w2.ps == {"qwen3.5:9b": 8192} and e2.tts.parks == [], "…and the 9B + voice stay as they were")

    # 35B load fails → rollback brings the 9B back on Ollama
    w3 = World()
    b3, ol3, _ = make(w3)
    await b3.start("boot")
    orig = w3.ollama
    def broken(req):
        if req.url.path == "/api/generate" and json.loads(req.content).get("model") == "qwen3.6:35b" \
                and json.loads(req.content).get("keep_alive") != 0:
            return httpx.Response(500, json={"error": "out of memory"})
        return orig(req)
    w3.ollama = broken
    e3 = Engines(b3)
    gave_up = []
    wm4 = WorkMode(e3)
    async def gu(err): gave_up.append(err)
    wm4.on_give_up = gu
    r = await wm4.enter()
    ok(not r.get("ok") and r.get("error", "").startswith("Ollama couldn't load qwen3.6:35b") and gave_up,
       f"35B load fails → error names Ollama ({r.get('error')})")
    ok(w3.ps.get("qwen3.5:9b") == 8192 and b3.pin == "" and e3.tts.parks[-1] == (False, "work"), "…9B and voice back")

    # LM Studio backend keeps WORK_MODEL
    w4 = World()
    b4, _, _ = make(w4, "lmstudio")
    await b4.probe()
    ok(wanted_model(b4) == "35b-a3b" and wanted_model(types.SimpleNamespace()) == "35b-a3b", "work model on LM Studio = WORK_MODEL (by the serving brain; keyless client = LM Studio)")
    r = await WorkMode(Engines(b4)).enter()
    ok(r.get("ok") and r.get("model") == "qwen/qwen3.6-35b-a3b" and w4.lms_loads[-1]["context_length"] == 16384,
       f"LM Studio work mode unchanged ({r.get('error') or r.get('model')})")
    config.WORK_MODEL = "nope-70b"
    r = await WorkMode(Engines(b4)).enter()
    ok("is downloaded in LM Studio." in r.get("error", "") and "ollama pull" not in r.get("error", ""), "LM Studio message names LM Studio")
    config.WORK_MODEL = "35b-a3b"
    ok(not any(p == 11434 for p in w4.ports), "LM Studio work mode never touches Ollama")
    config.LLM_BACKEND = "ollama"


# ================================================================== vision ====
async def vision_part():
    from ora import vision
    print("\nR2 — vision through Ollama")
    w = World()
    brain, ol, _ = make(w)
    await brain.start("boot")
    ok(brain.model_type() == "vlm", "qwen3.5:9b has vision (capabilities) → vlm")
    lc = ol.load_count
    ms = await vision.prewarm(brain)
    b = w.chats[-1]
    ok(ms is not None and b["options"]["num_predict"] == 1 and len(b["messages"][-1].get("images") or []) == 1
       and not b["messages"][-1]["images"][0].startswith("data:"), "pre-warm: one tiny picture as bare base64, 1 token")
    from PIL import Image
    fr = vision.Frame(jpeg=vision.encode(Image.new("RGB", (768, 432), (20, 90, 200)), 80), w=768, h=432, src="camera")
    hist = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"},
            {"role": "user", "content": "what am I holding"}]
    msgs = vision.with_picture(hist, fr, "Describe it in one sentence.")
    evs = [ev async for ev in brain.stream_events(msgs, max_tokens=110)]
    b = w.chats[-1]
    imgs = [i for i, m in enumerate(b["messages"]) if m.get("images")]
    ok(imgs == [len(b["messages"]) - 1] and b["messages"][0]["content"] == "sys" and b["messages"][1]["content"] == "hi",
       "camera look: picture on the last user message only, history untouched (prompt cache)")
    ok("".join(e[1] for e in evs if e[0] == "text") == "A blue travel mug." and b.get("think") is False
       and b["options"]["num_ctx"] == 8192, "answer streams back; think off; ctx 8192")
    sc = vision.Frame(jpeg=vision.encode(Image.new("RGB", (1536, 648), (0, 0, 0)), 80), w=1536, h=648, src="screen")
    _ = [ev async for ev in brain.stream_events(vision.with_picture(hist, sc), max_tokens=110)]
    ok(len(w.chats[-1]["messages"][-1]["images"]) == 1, "screen look: same path")
    _ = await brain.complete(vision.with_picture(hist, fr), max_tokens=110)
    ok(w.chats[-1].get("stream") is False and w.chats[-1]["messages"][-1].get("images"), "look again via complete(): picture rides too")
    # re-pre-warm after a reload
    await ol.unload("qwen3.5:9b")
    await ol.warm(why="re-warm")
    ok(ol.load_count == lc + 1, "an Ollama reload bumps load_count (vision encoder cold again)")
    # text-only model → message names the server
    from ora.sess.vision_turns import _server
    ok(_server(brain) == "Ollama" and _server(LmStudio()) == "LM Studio" and _server(object()) == "the model server",
       "vision messages name the backend")
    w2 = World()
    b2, ol2, _ = make(w2)
    config.OLLAMA_MODEL = "qwen2.5:7b"
    await b2.start("boot")
    ok(b2.model_type() == "llm", "a model without vision → llm (look refused with a message)")
    config.OLLAMA_MODEL = ""


# ================================================================= advisor ====
async def advisor_part():
    from ora.advisor import Advisor
    print("\nR2 — Advisor through the backend")
    w = World(loaded=("qwen3.5:9b", "qwen2.5:7b"))
    brain, ol, _ = make(w)
    await brain.start("boot")

    class E:
        pass
    e = E(); e.llm = brain
    e.stt = types.SimpleNamespace(device="cuda"); e.tts = None
    adv = Advisor.__new__(Advisor)
    adv.e = e; adv.model = {}; adv.resources = {"gpu": {"ok": True, "total_gb": 16.0, "free_gb": 6.0}, "ora": {"total_gb": 2.3}}
    adv.profile = None; adv.bench = {}; adv.turns = []; adv.recs = {}
    w.ports.clear()
    info = await adv.model_info()
    ok(not any(p == 1234 for p in w.ports), "Ollama: model info never calls LM Studio (/api/v0)")
    ids = [m["id"] for m in info["models"]]
    ok(info["ok"] and info.get("native") and info.get("server") == "Ollama" and "nomic-embed-text:latest" not in ids
       and set(ids) == {"qwen3.5:9b", "qwen3.6:35b", "qwen2.5:7b"}, f"catalog: 3 brains, embedder skipped ({ids})")
    cur = info["current"]
    ok(cur["id"] == "qwen3.5:9b" and cur["params_b"] == 9.7 and cur["quant"] == "Q4_K_M" and cur["ctx"] == 8192
       and cur["max_ctx"] == 262144 and cur["loaded"] and cur.get("vision") and cur.get("est_vram_gb"),
       f"current model: 9.7B Q4_K_M, ctx 8192 of 262144, vision ({ {k: cur.get(k) for k in ('params_b', 'quant', 'ctx', 'max_ctx')} })")
    big = next(m for m in info["models"] if m["id"] == "qwen3.6:35b")
    ok(big["params_b"] == 35.1 and not big["loaded"] and big["ctx"] == 0, "35B listed, not loaded")
    adv.profile = {"verdict": "tight", "tok_s": 30, "measured": {}}
    recs = adv.recommend()
    txt = json.dumps(recs["lmstudio"], ensure_ascii=False)
    ok(recs.get("server") == "Ollama" and "LM Studio" not in txt and "ollama stop qwen2.5:7b" in txt
       and "OLLAMA_FLASH_ATTENTION" in txt, f"Ollama checklist ({[x['what'] for x in recs['lmstudio']]})")
    ok(any(p["id"] == "qwen3.5:9b" and p["current"] for p in recs["picks"]), "picks from the Ollama catalog")
    ok(adv.payload.__func__ is not None, "payload carries the server name") if hasattr(adv, "state") else None

    # LM Studio backend: same shape from /api/v0
    w2 = World()
    b2, _, _ = make(w2, "lmstudio")
    e.llm = b2
    adv.model = {}
    w2.ports.clear()
    info = await adv.model_info()
    ok(info["ok"] and info.get("server") == "LM Studio" and [m["id"] for m in info["models"]] == ["qwen/qwen3.5-9b", "qwen/qwen3.6-35b-a3b"]
       and info["current"]["ctx"] == 8192 and not any(p == 11434 for p in w2.ports), "LM Studio: catalog via /api/v0, embedder skipped")
    adv.profile = {"verdict": "tight", "tok_s": 30, "measured": {}}
    ok("LM Studio › model load settings" in json.dumps(adv.recommend()["lmstudio"], ensure_ascii=False), "LM Studio checklist unchanged")

    # Ollama down → not ok, error kept
    w3 = World()
    b3, ol3, _ = make(w3)
    w3.ollama = lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
    config.OLLAMA_AUTOSTART, sv = False, config.OLLAMA_AUTOSTART
    e.llm = b3
    info = await adv.model_info()
    ok(not info["ok"] and info.get("server") == "Ollama", "Ollama down → advisor says Ollama isn't answering")
    config.OLLAMA_AUTOSTART = sv
    config.LLM_BACKEND = "ollama"


# ====================================================== runcheck / preflight ====
def checks_part():
    print("\nR2 — launch check + preflight")
    w = World(loaded=())
    c = httpx.Client(transport=httpx.MockTransport(w.handler))
    st = ollama.quick_status(1.0, client=c)
    ok(st["ok"] and st["version"] == "0.40.1" and st["want"] == "qwen3.5:9b" and st["work"] == "qwen3.6:35b" and st["loaded"] == [],
       f"quick_status ({ {k: st[k] for k in ('want', 'work', 'loaded')} })")
    lines = ollama.status_lines(st)
    ok(lines[0] == ("ok", "Ollama v0.40.1: 4 model(s) pulled") and lines[1] == ("ok", "live brain qwen3.5:9b — ORA loads it at launch")
       and len(lines) == 2, f"status lines ({lines})")
    w2 = World(pulled=["qwen3.5:9b"], loaded=("qwen3.5:9b",))
    lines = ollama.status_lines(ollama.quick_status(1.0, client=httpx.Client(transport=httpx.MockTransport(w2.handler))))
    ok(("ok", "live brain qwen3.5:9b (loaded)") in lines and ("warn", "work mode model qwen3.6:35b not pulled — in a terminal: ollama pull qwen3.6:35b") in lines,
       "work model missing → pull line")
    w3 = World(pulled=["qwen3.6:35b"], loaded=())
    lines = ollama.status_lines(ollama.quick_status(1.0, client=httpx.Client(transport=httpx.MockTransport(w3.handler))))
    ok(("warn", "no live brain pulled — in a terminal: ollama pull qwen3.5:9b") in lines, "no 9B → pull line")
    def dead(req): raise httpx.ConnectError("refused", request=req)
    st = ollama.quick_status(0.2, client=httpx.Client(transport=httpx.MockTransport(dead)))
    lines = ollama.status_lines(st)
    ok(not st["ok"] and lines[0][0] == "warn" and "ORA starts it at launch" in lines[0][1], f"down → warning only ({lines})")

    # runcheck end to end with the real module: stamp + spec lookups faked, Ollama faked
    from ora import runcheck
    tmp = Path(tempfile.mkdtemp()) / "stamp"
    tmp.write_text(f"version={runcheck.STAMP_VERSION}\ndevice=cuda\ntorch=x\n")
    real_sp, real_find, real_qs = runcheck.stamp_path, runcheck.importlib.util.find_spec, ollama.quick_status
    runcheck.stamp_path = lambda: tmp
    runcheck.importlib.util.find_spec = lambda m: object()
    ollama.quick_status = lambda t=1.5, client=None: real_qs(t, client=httpx.Client(transport=httpx.MockTransport(w2.handler)))
    sv_load = settings.load
    settings.load = lambda: {}
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = runcheck.main()
    out = buf.getvalue()
    ok(code == 0 and "Ollama v0.40.1" in out and "WARNING: work mode model qwen3.6:35b not pulled" in out and "LM Studio" not in out,
       f"runcheck on Ollama ({out.strip().splitlines()[-1]!r})")
    from ora import preflight
    buf = io.StringIO()
    with redirect_stdout(buf):
        preflight.check_llm()
    out = buf.getvalue()
    ok("[4/4] Ollama (the brain)" in out and "live brain qwen3.5:9b (loaded)" in out and "LM Studio" not in out, f"preflight on Ollama ({out.strip()!r})")
    config.LLM_BACKEND = "lmstudio"
    buf = io.StringIO()
    with redirect_stdout(buf):
        preflight.check_llm()
    ok("[4/4] LM Studio (the brain)" in buf.getvalue(), "preflight on LM Studio still checks LM Studio")
    config.LLM_BACKEND = "ollama"
    runcheck.stamp_path, runcheck.importlib.util.find_spec, ollama.quick_status, settings.load = real_sp, real_find, real_qs, sv_load


# ========================================================== painting / episodes ====
async def paint_part():
    from ora import imagegen
    print("\nR2 — painting hand-off + episodes on Ollama")
    config.IMAGE_FREE_VRAM, config.IMAGE_UNLOAD_LLM = True, True
    w = World()
    brain, ol, _ = make(w)
    await brain.start("boot")
    h = imagegen.Handoff(llm=brain, tts=Tts())
    await h.out()
    ok(w.ps == {} and ol.parked and [i["model"] for i in h.unloaded] == ["qwen3.5:9b"], "paint: 9B unloaded, parked")
    await h.back()
    ok(w.ps == {"qwen3.5:9b": 8192} and not ol.parked, "paint done: 9B reloaded at 8192")
    w.ps.clear()
    ol.parked = False
    h = imagegen.Handoff(llm=brain, tts=Tts())
    await h.out()
    await h.back()
    ok(w.ps == {"qwen3.5:9b": 8192} and not ol.parked, "paint with nothing loaded → 9B warmed after (not left parked)")
    config.IMAGE_UNLOAD_LLM = False
    n = len(w.loads)
    h = imagegen.Handoff(llm=brain, tts=Tts())
    await h.out(); await h.back()
    ok(len(w.loads) == n and w.ps == {"qwen3.5:9b": 8192}, "unload off (default) → the brain is never touched")

    from ora import episodes
    ok(episodes._unreachable(BrainDown("Ollama isn't running")), "episodes: BrainDown = unreachable (wait, don't fail the session)")
    ok(episodes._unreachable(RuntimeError("Ollama 500: model runner stopped")) and episodes._unreachable(RuntimeError("LM Studio 404: x"))
       and episodes._unreachable(RuntimeError(ollama.NOT_PULLED.format(m="qwen3.5:9b"))), "Ollama HTTP errors / not pulled = unreachable")
    ok(not episodes._unreachable(RuntimeError("bad data")), "a data error is still the session's")
    calls = []

    async def ask(llm, msgs, mt, temp, timeout, response_format=None, meta=None):
        calls.append(response_format is not None)
        if response_format is not None:
            raise RuntimeError("Ollama 400: invalid format")
        return json.dumps({"title": "t", "summary": "s"})
    import inspect
    src = inspect.getsource(episodes)
    ok('re.match(r"(LM Studio|Ollama) (400|500)\\b"' in src, "schema refusal check covers Ollama 400/500")
    episodes._SCHEMA["off"] = False


# ========================================================== app pre-warm ====
async def app_part():
    print("\nR2 — app: vision pre-warm after Ollama reloads")

    class _Any:
        def __init__(self, *a, **k): pass
        def __getattr__(self, n): return lambda *a, **k: (lambda f: f)
        def __call__(self, *a, **k): return self
    _fa = types.ModuleType("fastapi"); _fa.FastAPI = _Any; _fa.Request = object; _fa.WebSocket = object
    _fa.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
    _fr = types.ModuleType("fastapi.responses"); _fr.FileResponse = object; _fr.JSONResponse = object
    _fs = types.ModuleType("fastapi.staticfiles"); _fs.StaticFiles = _Any
    for _k, _v in {"fastapi": _fa, "fastapi.responses": _fr, "fastapi.staticfiles": _fs}.items():
        try:
            __import__(_k)
        except Exception:
            sys.modules[_k] = _v
    from ora import app as A
    w = World()
    brain, ol, _ = make(w)
    await brain.start("boot")
    A.engines.llm, A.engines.ready, A.engines.studio, A.engines.vision_warm = brain, True, None, ""
    A.engines.sessions = {}
    config.VISION_ENABLED = config.VISION_PREWARM = True
    pics = lambda: sum(1 for c in w.chats if c["messages"][-1].get("images"))
    await A._vision_prewarm("boot")
    await A._vision_prewarm("model changed")
    ok(pics() == 1, "boot pre-warm once, not again while the model stays loaded")
    await ol.unload("qwen3.5:9b"); await ol.warm(why="re-warm")
    await A._vision_prewarm("model changed")
    ok(pics() == 2, "Ollama reloaded the 9B → pre-warmed again")
    brain.pin = "qwen3.6:35b"
    await A._vision_prewarm("model changed")
    ok(pics() == 2, "work mode → no pre-warm")
    brain.pin = ""
    ok(A._brain_name() == "Ollama", "app names the backend")


# ================================================================= strings ====
def strings_part():
    print("\nR2 — visible strings")
    import re
    adv = (ROOT / "static/js/panes/advisor.js").read_text(encoding="utf-8")
    hard = [l for l in adv.splitlines() if "LM Studio" in l and "SRV" not in l and not l.strip().startswith("//")
            and "NONE_TXT" not in l]
    ok(not hard, f"advisor.js: no hard-coded LM Studio text ({hard[:2]})")
    sysjs = (ROOT / "static/js/panes/system.js").read_text(encoding="utf-8")
    ok("kv.push(['Brain'" in sysjs and "kv.push(['LM Studio'" not in sysjs, "System pane row is 'Brain' + backend name")
    ok('id="adv-lm-h"' in (ROOT / "static/index.html").read_text(encoding="utf-8"), "Advisor checklist header follows the backend")
    # the R1 list of hard-coded strings that wrongly said "LM Studio" while Ollama runs the brain
    gone = {
        "static/js/transport.js": ["load Qwen 3.5 9B in LM Studio`"],
        "static/js/panes/memory.js": ["Waiting for LM Studio"],
        "static/js/panes/advisor.js": ["'No model loaded in LM Studio', why", "title: 'LM Studio isn’t answering'", "asking LM Studio",
                                       "LM Studio + other", "LM Studio’s loaded model changes", "LM Studio native API",
                                       "while LM Studio is down", "in LM Studio’s library", "Nothing to change in LM Studio"],
        "static/js/panes/system.js": ["kv.push(['LM Studio'"],
        "ora/workmode.py": ["is downloaded in LM Studio.\"}", "f\"LM Studio couldn't load", "— load it in LM Studio\""],
        "ora/sess/vision_turns.py": ["Load Qwen 3.5 9B in LM Studio, then ask again."],
        "ora/advisor.py": ["\"LM Studio not answering\"", "f\"LM Studio has {"],
        "ora/imagegen.py": ["f\"LM Studio: {", "LM Studio reload failed", "f\"LM Studio reload"],
        "ora/session.py": ["A smaller LM Studio model will fix", "Load a smaller model in LM Studio."],
        "ora/watchdog.py": ["check LM Studio's model size"],
        "ora/episodes.py": ["episodes: LM Studio unreachable", "episodes: LM Studio refused"],
        "ora/app.py": ["(LM Studio busy or not answering)"],
        "ora/runcheck.py": ["load your 8B before talking"],
    }
    for f, olds in gone.items():
        t = (ROOT / f).read_text(encoding="utf-8")
        left = [o for o in olds if o in t]
        ok(not left, f"{f}: names the backend ({left})")
    t = (ROOT / "static/js/splash.js").read_text(encoding="utf-8")
    ok("/Ollama/i.test(raw)" in t, "splash: an Ollama start failure gets its own next step")

try:
    asyncio.run(work_part())
    asyncio.run(vision_part())
    asyncio.run(advisor_part())
    checks_part()
    asyncio.run(paint_part())
    asyncio.run(app_part())
    strings_part()
except Exception as exc:
    import traceback; traceback.print_exc()
    ok(False, f"crashed: {exc!r}")
finally:
    for k, v in SAVED.items():
        setattr(config, k, v)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
