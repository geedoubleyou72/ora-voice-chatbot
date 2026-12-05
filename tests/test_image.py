"""
A8 I1 headless tests — run with `python tests/test_image.py`.
Intent parsing, sizes, workflow fill, ComfyUI client against an in-memory
fake server (HTTP + websocket events), the GPU hand-off ordering (back always
runs), and the voice worker's park/unpark commands (real process, fake engine).
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except Exception:                       # headless VM: import-only stub, the tests inject their own HTTP
        sys.modules["httpx"] = types.ModuleType("httpx")

from ora import config, comfy as C, imagegen as G, tts_worker  # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


# ------------------------------------------------------------------ parse ----
def parse_cases():
    print("intent parsing")
    t2i = [
        ("Make me an image of a red fox in the snow", "a red fox in the snow"),
        ("Can you generate a picture of a lighthouse at dusk please", "a lighthouse at dusk"),
        ("draw me a robot playing chess", "a robot playing chess"),
        ("Create a wide poster of a neon city skyline", "a neon city skyline"),
        ("paint a watercolor of my shop at sunrise", None),
        ("show me a picture of a 1967 Mustang", "a 1967 Mustang"),
        ("ORA, make an illustration showing two cats on a roof", "two cats on a roof"),
        ("Making an image of a Star Wars type droid in the desert at sunset.", "a Star Wars type droid in the desert at sunset"),
        ("Make me an image of a dancing bear.", "a dancing bear"),
        ("Creating a picture of a castle", "a castle"),
        ("I want a picture of a sailboat at night", "a sailboat at night"),
        ("Can I get an image of a neon tiger", "a neon tiger"),
        ("I'd like a wide photo of the Grand Canyon", "the Grand Canyon"),
    ]
    for text, want in t2i:
        i = G.parse(text)
        good = i is not None and i.kind == "t2i" and (want is None or i.what.lower() == want.lower())
        ok(good, f"t2i: {text!r} → {i and i.what!r}")
    for text in ["What's a good picture frame size?", "remember my dog's name is Scout", "how do I make an image smaller in Photoshop?",
                 "tell me about the painting Starry Night", "make it shorter", "draw the curtains",
                 "should I paint the shop blue", "we drew a crowd yesterday",
                 "I was making a picture frame yesterday", "painting the fence took all day", "I want to see the picture you made"]:
        i = G.parse(text)
        ok(i is None, f"not an image request: {text!r} → {i}")
    for text in ["I need to draw a line under this", "let me draw a conclusion", "can you draw a bath", "draw a blank"]:
        ok(G.parse(text) is None, f"idiom ignored: {text!r}")
    e = G.parse("change the image so the sky is purple")
    ok(e is not None and e.kind == "edit" and "sky is purple" in e.what, f"edit: explicit → {e and e.what!r}")
    e = G.parse("edit that picture to add a hat")
    ok(e is not None and e.kind == "edit" and "add a hat" in e.what, f"edit: 'edit that picture' → {e and e.what!r}")
    ok(G.parse("make it more blue") is None, "bare 'make it more blue' ignored with no recent image")
    e = G.parse("make it more blue", have_image=True)
    ok(e is not None and e.kind == "edit" and e.weak, f"bare edit counts right after an image → {e}")
    ok(G.parse("add a moon in the corner", have_image=True).kind == "edit", "'add …' right after an image = edit")


def aspects():
    print("aspect + size")
    cases = {"make a wide picture of a canyon": "3:2", "make a phone wallpaper of stars": "9:16",
             "make a square logo of a fox": "1:1", "make a 16:9 image of a desert": "16:9",
             "make a tall poster of a jazz club": "2:3", "make an image of a cup": "1:1"}
    for t, want in cases.items():
        ok(G.aspect_of(t) == want, f"{t!r} → {G.aspect_of(t)} (want {want})")
    for a in ("1:1", "3:2", "2:3", "16:9", "9:16"):
        w, h = G.size_for(a, 1.0)
        mp_ = w * h / 1048576
        ok(w % 16 == 0 and h % 16 == 0 and 0.9 <= mp_ <= 1.1, f"size {a} → {w}x{h} ({mp_:.2f} MP, ×16)")
    ok(G.size_for("1:1", 1.0) == (1024, 1024), "1:1 at 1 MP = 1024×1024 (template default)")


def invented_text():
    print("no invented lettering")
    p = ('The image is a square cartoon illustration of a grey rabbit dancing in a disco. '
         'Across the top, bold neon green letters read "Get Down, Bunny!". '
         'A mirror ball hangs above. The lighting is purple and blue.')
    out = G.strip_invented_text(p, "a rabbit dancing in a disco")
    ok("Get Down" not in out and "mirror ball" in out and out.startswith("The image is"), f"slogan dropped: {out!r}")
    ok(G.strip_invented_text(p, 'a disco poster that says "Get Down, Bunny!"') == p, "kept when the request asks for words")
    ok(G.strip_invented_text(p, "a rabbit with a sign") == p, "kept when a sign is asked for")
    q = 'The image is a photo of text on a page. The text reads "hello". It is lit softly.'
    ok(G.strip_invented_text(q, "a fox") == q, "never strips more than half the description")


def workflows():
    print("API workflows")
    wf = G.fill("t2i", "a fox", width=1216, height=832, seed=7, steps=20)
    ok(wf["452"]["inputs"]["prompt"] == "a fox" and wf["456"]["inputs"]["width"] == 1216 and wf["456"]["inputs"]["height"] == 832, "t2i: prompt + size set")
    ok(wf["458"]["inputs"]["seed"] == 7 and wf["458"]["inputs"]["steps"] == 20 and wf["458"]["inputs"]["cfg"] == 1.0, "t2i: seed/steps set, cfg 1 (template)")
    ok(wf["461"]["inputs"]["filename_prefix"].startswith("ORA/"), "saved under output/ORA/")
    ok(G.load_workflow("t2i")["452"]["inputs"]["prompt"] == "", "fill() never mutates the file copy")
    links_ok = all(isinstance(v, list) and v[0] in wf for n in wf.values() for v in n["inputs"].values() if isinstance(v, list))
    ok(links_ok, "t2i: every link points at a node in the graph")
    e = G.fill("edit", "make the sky purple", width=0, height=0, source="ORA/ora_00001_.png [output]")
    ok(e["470"]["inputs"]["image"] == "ORA/ora_00001_.png [output]" and e["458"]["inputs"]["latent_image"] == ["452", 2], "edit: source + latent from the reference")
    ok(e["452"]["inputs"]["images.image_1"] == ["470", 0] and e["452"]["inputs"]["vae"] == ["454", 0], "edit: reference wired into the encoder")
    try:
        G.fill("edit", "x", width=0, height=0); ok(False, "edit without a source raises")
    except ValueError:
        ok(True, "edit without a source raises")
    ok(G.source_ref({"filename": "a.png", "subfolder": "ORA", "type": "output"}) == "ORA/a.png [output]", "output ref read in place (no upload)")
    for kind in ("t2i", "edit"):
        names = {n["class_type"] for n in G.load_workflow(kind).values()}
        ok(not names & {"TextGenerate", "ComfySwitchNode", "PreviewAny", "SaveImageAdvanced"}, f"{kind}: enhancer + UI-only nodes removed")


def yaml_and_cmd():
    print("headless launch")
    with tempfile.TemporaryDirectory() as d:
        saved = config.COMFY_ROOT
        config.COMFY_ROOT = d
        try:
            for n in ("checkpoints", "diffusion_models", "text_encoders", "vae", "controlnet", "t2i_adapter"):
                (Path(d) / "ComfyUI-Shared" / "models" / n).mkdir(parents=True)
            y = C.write_model_paths_yaml(Path(d) / "x.yaml").read_text()
            ok("base_path:" in y and "diffusion_models: diffusion_models" in y and "text_encoders: text_encoders" in y, "model-paths YAML lists Desktop's shared folders")
            ok("controlnet: |" in y and "t2i_adapter" in y, "controlnet also searches t2i_adapter (as Desktop does)")
            cmd, cwd = C.launch_command(8188)
            ok(cmd[1] == "main.py" and "--extra-model-paths-config" in cmd and "--output-directory" in cmd and "--disable-auto-launch" in cmd, "launch line has paths + no browser")
            ok(str(cwd).endswith(str(Path("ComfyUI-Installs") / config.COMFY_INSTANCE / "ComfyUI")), f"runs from the instance folder ({config.COMFY_INSTANCE})")
        finally:
            config.COMFY_ROOT = saved


# ------------------------------------------------------- fake ComfyUI ----
class Resp:
    def __init__(self, code, body=None, content=b""):
        self.status_code, self._b, self.content = code, body, content
        self.text = json.dumps(body) if body is not None else ""
    def json(self): return self._b


class FakeComfy:
    """In-memory ComfyUI: /system_stats, /prompt, /history, /view, /free, /interrupt, /upload/image."""
    def __init__(self, *, up=True, fail_node=None, delay=0.3, reject=False):
        self.up, self.fail_node, self.delay, self.reject = up, fail_node, delay, reject
        self.jobs, self.calls, self.freed, self.interrupted = {}, [], 0, 0
    async def get(self, url, **kw):
        self.calls.append(("GET", url.split("8188", 1)[-1]))
        if not self.up:
            raise OSError("connection refused")
        if url.endswith("/system_stats"):
            return Resp(200, {"devices": [{"vram_free": 12 * 1024 ** 3, "vram_total": 16 * 1024 ** 3}]})
        if "/history/" in url:
            pid = url.rsplit("/", 1)[-1]
            j = self.jobs.get(pid)
            if j is None or time.time() < j["done_at"]:
                return Resp(200, {})
            if self.fail_node:
                return Resp(200, {pid: {"outputs": {}, "status": {"status_str": "error", "completed": False,
                            "messages": [["execution_error", {"node_type": self.fail_node, "exception_message": "CUDA out of memory"}]]}}})
            return Resp(200, {pid: {"outputs": {"461": {"images": [{"filename": "ora_00001_.png", "subfolder": "ORA", "type": "output"}]}},
                                    "status": {"status_str": "success", "completed": True}}})
        if url.endswith("/view"):
            return Resp(200, None, b"\x89PNG fake")
        return Resp(404, {})
    async def post(self, url, **kw):
        path = url.split("8188", 1)[-1]
        self.calls.append(("POST", path))
        if not self.up:
            raise OSError("connection refused")
        if path == "/prompt":
            if self.reject:
                return Resp(400, {"error": {"message": "Prompt outputs failed validation"},
                                  "node_errors": {"451": {"class_type": "UNETLoader", "errors": [{"message": "Value not in list", "details": "unet_name: 'x' not in []"}]}}})
            pid = f"p{len(self.jobs) + 1}"
            self.jobs[pid] = {"wf": kw["json"]["prompt"], "done_at": time.time() + self.delay}
            return Resp(200, {"prompt_id": pid, "number": 1, "node_errors": {}})
        if path == "/free":
            self.freed += 1; return Resp(200, {})
        if path == "/interrupt":
            self.interrupted += 1; return Resp(200, {})
        if path == "/upload/image":
            return Resp(200, {"name": kw["files"]["image"][0], "subfolder": kw["data"]["subfolder"], "type": "input"})
        return Resp(404, {})


async def client_tests():
    print("ComfyUI client (fake server)")
    fc = FakeComfy()
    cl = C.ComfyClient("http://127.0.0.1:8188", http=fc)
    cl._ws_open = lambda: asyncio.sleep(0, result=None)        # VM has no websockets: poll path
    ok(await cl.alive() is not None, "alive() when up")
    st = await cl.ensure_running()
    ok(st["ok"] and not st["launched"], "ensure_running: already up → no launch")
    seen = []
    out = await cl.run(G.fill("t2i", "a fox", width=1024, height=1024), on_progress=lambda e: seen.append(e))
    ok(out["images"][0]["filename"] == "ora_00001_.png" and out["prompt_id"] == "p1", "run(): queued, polled /history, image ref returned")
    ok(fc.jobs["p1"]["wf"]["452"]["inputs"]["prompt"] == "a fox", "the filled workflow is what was queued")
    ok(str(C.output_path(out["images"][0])).replace("\\", "/").endswith("ComfyUI-Shared/output/ORA/ora_00001_.png"), "output path under ComfyUI-Shared/output/ORA")
    ok(await cl.fetch(out["images"][0]) == b"\x89PNG fake", "fetch() via /view")
    ok(await cl.upload(b"x", "drop.png") == "ORA/drop.png", "upload() → LoadImage name in ORA/")
    ok(await cl.free() and fc.freed == 1, "free() posts /free")
    try:
        await C.ComfyClient("http://127.0.0.1:8188", http=FakeComfy(reject=True)).queue({"1": {}})
        ok(False, "validation error raises")
    except C.ComfyError as exc:
        ok("UNETLoader" in str(exc) and "Value not in list" in str(exc), f"validation error is readable: {str(exc)[:80]}")
    bad = C.ComfyClient("http://127.0.0.1:8188", http=FakeComfy(fail_node="KSampler", delay=0.1))
    bad._ws_open = lambda: asyncio.sleep(0, result=None)
    try:
        await bad.run(G.fill("t2i", "x", width=512, height=512)); ok(False, "execution error raises")
    except C.ComfyError as exc:
        ok("KSampler" in str(exc) and "out of memory" in str(exc), f"execution error surfaces node + message: {exc}")
    saved = config.COMFY_AUTOSTART
    config.COMFY_AUTOSTART = False
    try:
        await C.ComfyClient("http://127.0.0.1:8188", http=FakeComfy(up=False)).ensure_running(); ok(False, "down + no autostart raises")
    except C.ComfyError as exc:
        ok("isn't running" in str(exc), "down + autostart off → clear message")
    finally:
        config.COMFY_AUTOSTART = saved
    # websocket events
    E = C.ws_event
    ok(E({"type": "progress", "data": {"value": 5, "max": 25, "prompt_id": "a"}}, "a") == {"kind": "progress", "step": 5, "steps": 25, "node": None}, "ws: progress")
    ok(E({"type": "progress", "data": {"value": 5, "max": 25, "prompt_id": "b"}}, "a") is None, "ws: other jobs ignored")
    ok(E({"type": "executing", "data": {"node": None, "prompt_id": "a"}}, "a") == {"kind": "done"}, "ws: executing node=None → done")
    ok(E({"type": "execution_error", "data": {"prompt_id": "a", "node_type": "VAEDecode", "exception_message": "boom"}}, "a")["kind"] == "error", "ws: error")
    ok(E({"type": "status", "data": {}}, "a") is None, "ws: status noise ignored")

    class FakeWS:
        def __init__(self, msgs): self.msgs = list(msgs)
        async def recv(self):
            if not self.msgs:
                await asyncio.sleep(10)
            return self.msgs.pop(0)
        async def close(self): pass
    msgs = [b"\x00preview", json.dumps({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": "p1"}}),
            json.dumps({"type": "progress", "data": {"value": 2, "max": 2, "prompt_id": "p1"}}),
            json.dumps({"type": "executing", "data": {"node": None, "prompt_id": "p1"}})]
    evs = []
    await cl._follow_ws(FakeWS(msgs), "p1", lambda e: evs.append(e), 5)
    ok([e["kind"] for e in evs] == ["progress", "progress", "done"], "ws follow: binary previews skipped, steps relayed, stops on done")


# ------------------------------------------------------------ hand-off ----
class FakeLLM:
    def __init__(self, order, *, v1=True, rewrite="The image is a photograph of a red fox standing in fresh snow, soft light.", fail=False):
        self.order, self.v1, self.text, self.fail = order, v1, rewrite, fail
    async def complete(self, msgs, **kw):
        self.order.append("rewrite")
        if self.fail:
            raise RuntimeError("LM Studio 500")
        return "Here is the description: " + self.text
    async def unload_all(self):
        self.order.append("llm.unload")
        if not self.v1:
            return {"ok": False, "unloaded": [], "ms": 0, "error": "LM Studio has no v1 API"}
        return {"ok": True, "unloaded": [{"model": "llama-3.1-8b", "instance_id": "llama-3.1-8b", "context_length": 8192}], "ms": 5}
    async def reload(self, inst):
        self.order.append(("llm.reload", inst[0]["context_length"])); return {"ok": True, "ms": 5}


class FakeTTS:
    def __init__(self, order): self.order = order
    async def park(self, on=True, timeout=60, **kw):
        self.order.append("voice.park" if on else "voice.unpark"); return {"ok": True, "ms": 3, "modules": 4}


class OrderComfy(C.ComfyClient):
    def __init__(self, order, fc):
        super().__init__("http://127.0.0.1:8188", http=fc); self.order = order
        self._ws_open = lambda: asyncio.sleep(0, result=None)
    async def ensure_running(self, **kw):
        self.order.append("comfy.up"); return {"ok": True}
    async def run(self, wf, **kw):
        self.order.append("comfy.run"); return await super().run(wf, **kw)
    async def free(self):
        self.order.append("comfy.free"); return True


async def handoff_tests():
    print("GPU hand-off + paint()")
    with tempfile.TemporaryDirectory() as d:
        saved_root, saved_unload = config.ROOT, config.IMAGE_UNLOAD_LLM
        config.ROOT = Path(d)
        try:
            order = []
            res = await G.paint(G.Intent("t2i", "a fox", "1:1"), llm=FakeLLM(order), tts=FakeTTS(order),
                                comfy=OrderComfy(order, FakeComfy(delay=0.1)))
            ok(res["ok"] and "llm.unload" not in order and not any(isinstance(o, tuple) for o in order)
               and order.index("voice.park") < order.index("comfy.run") < order.index("voice.unpark"),
               f"A8.1 default: 8B stays loaded, only the voice parks ({order})")
            config.IMAGE_UNLOAD_LLM = True                 # the rest exercises the full unload path
            order, stages = [], []
            res = await G.paint(G.Intent("t2i", "a red fox in the snow", "3:2"), llm=FakeLLM(order), tts=FakeTTS(order),
                                comfy=OrderComfy(order, FakeComfy(delay=0.2)), on_status=lambda e: stages.append(e["stage"]))
            ok(res["ok"] and res["file"].replace("\\", "/").endswith("output/ORA/ora_00001_.png"), f"paint ok → {res.get('file')}")
            want = ["rewrite", "llm.unload", "voice.park", "comfy.up", "comfy.run", "comfy.free", "voice.unpark", ("llm.reload", 8192)]
            ok(order == want, f"order: rewrite while 8B loaded → unload → park → paint → free → voice back → LLM back  ({order})")
            ok(res["prompt"].startswith("The image is") and "Here is" not in res["prompt"], "rewrite label stripped")
            ok((res["width"], res["height"]) == G.size_for("3:2"), "size from aspect")
            ok(stages[0] == "writing" and "painting" in stages and stages[-2:] == ["restoring", "done"], f"status stages: {stages}")
            j = (Path(d) / "logs" / "metrics" / "images.jsonl").read_text().strip().splitlines()
            ok(len(j) == 2 and all(json.loads(r)["ok"] is True for r in j), "images.jsonl: one row per job")

            order = []
            res = await G.paint(G.Intent("t2i", "a fox", "1:1"), llm=FakeLLM(order), tts=FakeTTS(order),
                                comfy=OrderComfy(order, FakeComfy(fail_node="KSampler", delay=0.1)))
            ok(not res["ok"] and "out of memory" in res["error"], f"failure reported: {res.get('error')}")
            ok(order[-3:] == ["comfy.free", "voice.unpark", ("llm.reload", 8192)], "failure still frees Comfy and restores voice + LLM")

            order = []
            class Down(OrderComfy):
                async def ensure_running(self, **kw):
                    self.order.append("comfy.up"); raise C.ComfyError("ComfyUI isn't running")
            res = await G.paint(G.Intent("t2i", "a fox", "1:1"), llm=FakeLLM(order), tts=FakeTTS(order), comfy=Down(order, FakeComfy()))
            ok(not res["ok"] and "isn't running" in res["error"] and "voice.unpark" in order, "Comfy down → error + hand-off back")

            order = []
            res = await G.paint(G.Intent("t2i", "a lighthouse at dusk", "1:1"), llm=FakeLLM(order, fail=True), tts=FakeTTS(order),
                                comfy=OrderComfy(order, FakeComfy(delay=0.1)))
            ok(res["ok"] and res["prompt"] == "a lighthouse at dusk", "rewrite failure → paints the words as spoken")

            order = []
            res = await G.paint(G.Intent("t2i", "a fox", "1:1"), llm=FakeLLM(order, v1=False), tts=FakeTTS(order),
                                comfy=OrderComfy(order, FakeComfy(delay=0.1)))
            ok(res["ok"] and "notes" in res and not any(isinstance(o, tuple) for o in order), "LM Studio < 0.4: no unload, no reload, still paints, noted")

            saved = config.IMAGE_FREE_VRAM
            config.IMAGE_FREE_VRAM = False
            order = []
            res = await G.paint(G.Intent("t2i", "a fox", "1:1"), llm=FakeLLM(order), tts=FakeTTS(order), comfy=OrderComfy(order, FakeComfy(delay=0.1)))
            config.IMAGE_FREE_VRAM = saved
            ok(res["ok"] and "llm.unload" not in order and "voice.park" not in order, "IMAGE_FREE_VRAM off → no hand-off")

            class SlowFree:
                def __init__(self): self.polls = 0
                async def free(self): return True
                async def vram_free_gb(self):
                    self.polls += 1
                    return 3.0 if self.polls < 3 else 13.5
            order = []
            sf = SlowFree()
            h = G.Handoff(FakeLLM(order), FakeTTS(order), sf)
            await h.out(); t = time.time(); await h.back()
            ok(sf.polls == 3 and order[-1] == ("llm.reload", 8192), f"back() waits for ComfyUI to really free VRAM before reloading the LLM ({sf.polls} polls)")
            saved_w = config.IMAGE_FREE_WAIT_S
            config.IMAGE_FREE_WAIT_S = 1
            class NeverFree(SlowFree):
                async def vram_free_gb(self): return 2.0
            order = []
            h = G.Handoff(FakeLLM(order), FakeTTS(order), NeverFree())
            await h.out(); t = time.time(); await h.back()
            config.IMAGE_FREE_WAIT_S = saved_w
            ok(time.time() - t < 3 and ("llm.reload", 8192) in order, "VRAM wait is capped; LLM reloads anyway")

            order = []
            h = G.Handoff(FakeLLM(order), FakeTTS(order), None)
            await h.out(); await h.back(); await h.back()
            ok(order.count("voice.unpark") == 1, "back() is idempotent")

            order = []
            res = await G.paint(G.Intent("edit", "make the sky purple", "1:1"), llm=FakeLLM(order, rewrite="Change the sky to a deep purple; keep everything else the same."),
                                tts=FakeTTS(order), comfy=OrderComfy(order, FakeComfy(delay=0.1)), source="ORA/ora_00001_.png [output]")
            ok(res["ok"] and res["kind"] == "edit", "edit job runs with a source")
        finally:
            config.ROOT, config.IMAGE_UNLOAD_LLM = saved_root, saved_unload


# -------------------------------------------------------- worker park ----
def worker_park():
    print("voice worker park/unpark (process, fake engine)")
    ctx = mp.get_context("spawn")
    cmd_p, cmd_c = ctx.Pipe(duplex=False)
    evt_p, evt_c = ctx.Pipe(duplex=False)
    with tempfile.TemporaryDirectory() as d:
        pr = ctx.Process(target=tts_worker.main, args=(cmd_p, evt_c, {"engine": "fake", "cache_dir": d}), daemon=True)
        pr.start()
        got = []
        def until(op, timeout=10):
            t0 = time.time()
            while time.time() - t0 < timeout:
                if evt_p.poll(0.05):
                    m = evt_p.recv(); got.append(m)
                    if m[0] == op:
                        return m
            return None
        ok(until("ready") is not None, "fake worker ready")
        cmd_c.send(("park",))
        m = until("parked")
        ok(m is not None and m[2] >= 1, f"park → parked ({m and round(m[1])} ms, {m and m[2]} modules)")
        cmd_c.send(("say", 1, 0, "Spoken while parked.", {"temperature": 0.5}))
        m = until("audio")
        ok(m is not None, "speech while parked still renders")
        ok(any(x[0] == "unparked" for x in got) and any(x[0] == "log" and "while parked" in x[2] for x in got), "…after restoring the voice first (logged)")
        cmd_c.send(("park",)); until("parked")
        cmd_c.send(("unpark",))
        ok(until("unparked") is not None, "unpark → unparked")
        cmd_c.send(("quit",)); pr.join(5)


async def proxy_park():
    print("proxy park() maps worker events")
    from ora.tts import TtsProxy
    loop = asyncio.get_running_loop()
    p = TtsProxy(loop, lambda m: None)
    sent = []
    p._send = lambda msg: (sent.append(msg), True)[1]
    async def answer():
        await asyncio.sleep(0.05); p._handle(("parked", 12.0, 4))
    asyncio.ensure_future(answer())
    r = await p.park(True, timeout=2)
    ok(sent == [("park",)] and r["ok"] and p.parked, f"park(True) → {r}")
    async def answer2():
        await asyncio.sleep(0.05); p._handle(("park_err", "cuda busy"))
    asyncio.ensure_future(answer2())
    r = await p.park(False, timeout=2)
    ok(not r["ok"] and "cuda busy" in r["error"] and p.parked, "park error surfaces, state unchanged")
    r = await p.park(False, timeout=0.2)
    ok(not r["ok"] and "no answer" in r["error"], "no answer → timeout result, never hangs")
    p._send = lambda msg: False
    r = await p.park(True, timeout=1)
    ok(not r["ok"] and "not running" in r["error"], "worker down → clear error")


def main():
    parse_cases()
    aspects()
    invented_text()
    workflows()
    yaml_and_cmd()
    asyncio.run(client_tests())
    asyncio.run(handoff_tests())
    worker_park()
    asyncio.run(proxy_park())
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
