"""
A8 I2 headless tests - run with `python tests/test_studio.py`.
The Studio (one job at a time, progress relay, registry, cancel, uploads) and
the session intercept end to end: spoken request -> "Painting now" -> hand-off
after that line rendered -> image_done -> "Here it is" -> queued utterances
answered; "stop" while painting; edits; failures. Real TTS worker (fake
engine), fake STT/LLM/ComfyUI/WebSocket.
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_image as TI                              # noqa: E402  (stubs httpx when missing)
from ora import comfy as C, config, imagegen as G, settings  # noqa: E402
from ora import studio as S                          # noqa: E402

PASS = FAIL = 0


def ok(cond, name):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ok   {name}")
    else:
        FAIL += 1; print(f"  FAIL {name}")


class FakeWS:
    def __init__(self): self.json, self.bin = [], []
    async def send_text(self, s):
        import json; self.json.append(json.loads(s))
    async def send_bytes(self, b): self.bin.append(b)
    def types(self): return [m["type"] for m in self.json]
    def of(self, t): return [m for m in self.json if m["type"] == t]


class FakeStt:
    model_name, device, compute = "fake", "cpu", "int8"
    def __init__(self, text="hi"): self.text = text
    async def transcribe(self, audio): return self.text
    async def run(self, fn, *a): return fn(*a)


class FakeLlm:
    def __init__(self, order=None, reply="Sure thing, it's half past three right now."):
        self.order, self.reply, self.calls = order if order is not None else [], reply, 0
    async def stream_chat(self, messages, **kw):
        self.calls += 1; self.order.append("chat")
        for i in range(0, len(self.reply), 6):
            await asyncio.sleep(0.003); yield self.reply[i:i + 6]
    async def complete(self, msgs, **kw):
        self.order.append("rewrite")
        return "A photograph of a red fox standing in fresh snow at dawn, soft golden light."
    async def unload_all(self): return {"ok": True, "unloaded": []}
    async def reload(self, inst): return {"ok": True}


class FakeHealth:
    listeners = set()
    def payload(self): return {"ready": True}
    def gpu_snapshot(self): return {"ok": True, "free_gb": 6.0}


class Comfy(C.ComfyClient):
    """FakeComfy over HTTP, no websocket, no launch; records the order of events."""
    def __init__(self, order, fc, up=True):
        super().__init__("http://127.0.0.1:8188", http=fc)
        self.order, self.up = order, up
        self._ws_open = lambda: asyncio.sleep(0, result=None)
    async def ensure_running(self, **kw):
        self.order.append("comfy.up")
        if not self.up:
            raise C.ComfyError("ComfyUI isn't running - start ComfyUI, or turn on auto-start in Tune > Images")
        return {"ok": True}
    async def run(self, wf, **kw):
        self.order.append("comfy.run"); self.last_wf = wf
        return await super().run(wf, **kw)
    async def free(self):
        self.order.append("comfy.free"); return True
    async def interrupt(self):
        self.order.append("comfy.interrupt"); await super().interrupt()
    async def upload(self, data, name, subfolder=None):
        self.order.append(("comfy.upload", name)); return await super().upload(data, name, subfolder)


class Engines:
    pass


async def wait_for(cond, limit=10.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        if cond():
            return True
        await asyncio.sleep(0.02)
    return False


def unit():
    print("studio units")
    ok(S.sniff(b"\x89PNG\r\n\x1a\n....") == ".png" and S.sniff(b"\xff\xd8\xff\xe0") == ".jpg", "sniff png / jpg")
    ok(S.sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ".webp" and S.sniff(b"RIFF\x00\x00\x00\x00WAVE") is None, "sniff webp, not wav")
    ok(S.sniff(b"hello") is None, "sniff rejects text")
    ok("isn't running" in S.spoken_failure("ComfyUI isn't running - start ComfyUI, or turn on auto-start"), "spoken: not running")
    ok("wouldn't start" in S.spoken_failure("ComfyUI didn't answer within 180 s"), "spoken: start timeout")
    ok("out of memory" in S.spoken_failure("KSampler: CUDA out of memory"), "spoken: OOM")
    ok("on screen" in S.spoken_failure("weird thing"), "spoken: fallback")
    keys = [k for k, s in settings.SCHEMA.items() if s["section"] == "images"]
    ok(("images", "Images") in settings.SECTIONS and len(keys) == 9, f"Tune > Images section ({len(keys)} keys)")
    ok(all(hasattr(config, settings.SCHEMA[k]["attr"]) for k in keys), "every Images key maps to a config attribute")
    a, e = settings.apply({"image_steps": 99, "image_aspect": "16:9", "comfy_autostart": "false"}, persist=False)
    ok(config.IMAGE_STEPS == 50 and config.IMAGE_ASPECT == "16:9" and config.COMFY_AUTOSTART is False, f"clamped/coerced: {a}")
    settings.apply({"image_steps": 25, "image_aspect": "auto", "comfy_autostart": True}, persist=False)
    a, _ = settings.apply({"image_aspect": "7:5"}, persist=False)
    ok(a == {} and config.IMAGE_ASPECT == "auto", "unknown shape rejected")
    import numpy as np
    from ora import audio as A
    x = np.concatenate([np.zeros(480, np.float32), np.full(2400, 0.2, np.float32)])     # speech 20 ms in
    y, added = A.ensure_lead(x, 24000, 120)
    ok(abs(added - 100) < 1 and np.nonzero(np.abs(y) > 0.004)[0][0] == 2880, f"first clause gets 120 ms lead (+{added:.0f} ms)")
    y, added = A.ensure_lead(np.concatenate([np.zeros(4800, np.float32), x]), 24000, 120)
    ok(added == 0, "existing lead left alone")
    lead_silence_patch()
    from ora.session import _CANCEL
    for t in ["stop", "Stop.", "cancel that", "ORA, stop painting", "never mind", "okay stop it", "forget it", "cancel the image please"]:
        ok(bool(_CANCEL.match(t)), f"cancel phrase: {t!r}")
    for t in ["stop the music later and tell me the time", "don't stop", "what's a good stopping point"]:
        ok(not _CANCEL.match(t), f"not a cancel: {t!r}")


async def session_flow(tmp: Path):
    print("session intercept end to end")
    import numpy as np
    from ora.session import Session
    from ora.tts import TtsProxy
    config.MEMORY_DIR = str(tmp / "mem")
    config.ROOT = tmp
    config.HIBERNATE_MINUTES = 0
    config.TTS_ENGINE = "fake"
    config.IMAGE_FREE_VRAM = True
    config.IMAGE_UNLOAD_LLM = False
    config.IMAGE_VRAM_RESTORE_GB = 1.0
    loop = asyncio.get_running_loop()
    order: list = []
    e = Engines()
    e.vad = TI_vad()
    e.stt = FakeStt()
    e.llm = FakeLlm(order)
    e.health = FakeHealth()
    e.sessions = {}
    e.tts = TtsProxy(loop, lambda m: None)
    await loop.run_in_executor(None, e.tts.start)
    ok(await e.tts.wait_ready(30), "tts ready")
    real_park = e.tts.park

    async def park(on=True, timeout=60.0, **kw):
        order.append("voice.park" if on else "voice.unpark")
        return await real_park(on, timeout)
    e.tts.park = park
    e.studio = S.Studio(e)
    fc = TI.FakeComfy(delay=0.4)
    e.studio.comfy = Comfy(order, fc)
    config.COMFY_URL = "http://127.0.0.1:8188"

    ws = FakeWS()
    s = Session(ws, e, "t")
    e.sessions["t"] = s
    e.tts.on_event = lambda m: (loop.create_task(s.on_tts_event(m)) if m[0] in ("audio", "done", "skipped", "error") else None)
    await s.hello()
    ok("image" in ws.of("hello")[0] and ws.of("hello")[0]["image"] is None, "hello carries image job (none)")
    await s.set_mic(True)

    # ---- spoken request
    e.stt = FakeStt("Make me a wide image of a red fox in the snow")
    await s.start_turn(audio=np.zeros(16000, np.float32))
    await asyncio.wait_for(s.turn.task, 15)
    ok(e.llm.calls == 0, "image request never reached the chat model")
    ok([m["text"] for m in ws.of("reply")][-1] == "Painting now.", "ORA says 'Painting now.'")
    ok(e.studio.busy(), "studio busy after the turn")
    ok(await wait_for(lambda: s.state == "painting", 5), f"state -> painting ({s.state})")
    hello2 = FakeWS(); s2 = Session(hello2, e, "t2"); await s2.hello()
    ok(hello2.of("hello")[0]["image"] and hello2.of("hello")[0]["image"]["stage"] in S.CANCELLABLE + ("restoring",),
       "a reconnecting tab gets the running job")
    await s2.close()

    # said while painting: queued, never answered with a parked voice
    await s.handle_text("what time is it")
    await asyncio.wait_for(s.turn.task, 5)
    ok(e.llm.calls == 0 and s.queued == ["what time is it"], "question while painting is queued")
    ok(ws.of("image_queued") and ws.of("image_queued")[-1]["waiting"] == 1, "client told it's queued")

    ok(await wait_for(lambda: not e.studio.busy(), 15), "job finished")
    done = ws.of("image_done")
    ok(len(done) == 1 and done[0]["url"].startswith("/api/image/") and done[0]["width"] == 1248, f"image_done: {done and done[0]['url']}")
    iid = done[0]["id"]
    rec = e.studio.get(iid)
    ok(rec and rec["file"].endswith("ora_00001_.png") and rec["ref"]["subfolder"] == "ORA", "registry has the file")
    ok(order.index("rewrite") < order.index("voice.park") < order.index("comfy.run") < order.index("voice.unpark"),
       f"order rewrite -> park -> paint -> unpark ({[o for o in order if o != 'chat']})")
    prog = ws.of("image_progress")
    stages = [p["stage"] for p in prog]
    ok(stages[0] == "queued" and "writing" in stages and "painting" in stages and "restoring" in stages, f"progress stages {sorted(set(stages))}")
    ok(prog[0]["width"] == 1248 and prog[0]["height"] == 832, "card gets the shape up front (wide = 3:2)")

    ok(await wait_for(lambda: e.llm.calls == 1 and s.turn is None, 15), "queued question answered after the image")
    replies = [m["text"] for m in ws.of("reply")]
    ok("Here it is." in replies and replies.index("Here it is.") < len(replies) - 1, f"'Here it is.' spoken before the answer ({replies[-3:]})")
    ok(s.state == "listening", f"back to listening ({s.state})")
    att = ws.of("image_attach")
    here = [m for m in ws.of("reply") if m["text"] == "Here it is."]
    ok(len(att) == 1 and att[0]["id"] == iid and here and att[0]["turn"] == here[0]["turn"],
       f"picture attached to the 'Here it is.' reply ({att})")
    hist = [h["content"] for h in s.history]
    ok(any("Finished: painted" in h for h in hist), "history notes the finished image")

    # ---- follow-up edit ("make it ..." right after)
    order.clear()
    await s.handle_text("make the sky purple")
    await asyncio.wait_for(s.turn.task, 10)
    ok([m["text"] for m in ws.of("reply")][-1] == "Changing it now.", "bare follow-up = edit")
    ok(await wait_for(lambda: not e.studio.busy(), 15), "edit finished")
    wf = e.studio.comfy.last_wf
    ok(wf["470"]["inputs"]["image"] == "ORA/ora_00001_.png [output]", f"edit reads the last ORA image in place ({wf['470']['inputs']['image']})")
    ok(ws.of("image_done")[-1]["source_id"] == iid, "edit card points at its source")

    # ---- cancel by voice while painting
    await asyncio.sleep(0.3)
    fc.delay = 5.0
    order.clear()
    await s.handle_text("draw me a lighthouse at dusk")
    await asyncio.wait_for(s.turn.task, 10)
    ok(await wait_for(lambda: e.studio.job and e.studio.job["stage"] == "painting", 10), "painting")
    e.stt = FakeStt("ORA, stop painting")
    await s.start_turn(audio=__import__("numpy").zeros(8000, "float32"))
    await asyncio.wait_for(s.turn.task, 5)
    ok(await wait_for(lambda: not e.studio.busy(), 10), "cancel ends the job fast")
    f = ws.of("image_failed")[-1]
    ok(f["cancelled"] and "comfy.interrupt" in order and fc.interrupted >= 1, f"ComfyUI interrupted, card says stopped ({order})")
    ok(order[-1] == "voice.unpark" or "voice.unpark" in order, "voice restored after cancel")
    ok(await wait_for(lambda: "Stopped." in [m["text"] for m in ws.of("reply")], 5), "ORA says 'Stopped.'")
    fc.delay = 0.3

    # ---- dropped image -> edit uploads it
    await asyncio.sleep(0.3)
    order.clear()
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 100
    up = e.studio.register_upload(png, "shop door.png")
    ok(Path(up["file"]).exists() and up["file"].endswith(".png"), "upload saved under images/dropped")
    try:
        e.studio.register_upload(b"not an image", "x.txt"); bad = False
    except ValueError:
        bad = True
    ok(bad, "non-image upload refused")
    await s.handle_text("change the picture so the door is red")
    await asyncio.wait_for(s.turn.task, 10)
    ok(await wait_for(lambda: not e.studio.busy(), 15), "edit of dropped image finished")
    ok(any(isinstance(o, tuple) and o[0] == "comfy.upload" for o in order), f"dropped image uploaded to ComfyUI ({order})")
    ok(e.studio.comfy.last_wf["470"]["inputs"]["image"].startswith("ORA/"), "edit reads the uploaded copy")

    # ---- ComfyUI down: spoken reason, voice back
    await asyncio.sleep(0.3)
    order.clear()
    e.studio.comfy.up = False
    await s.handle_text("make an image of a castle on a hill")
    await asyncio.wait_for(s.turn.task, 10)
    ok(await wait_for(lambda: not e.studio.busy(), 10), "failed job ends")
    f = ws.of("image_failed")[-1]
    ok(not f["cancelled"] and "isn't running" in f["error"], "image_failed carries the reason")
    ok("voice.unpark" in order, "voice restored after a failure")
    ok(await wait_for(lambda: any("isn't running" in m["text"] for m in ws.of("reply")), 5), "ORA says why")
    ok(any(m["type"] == "notice" and m["level"] == "error" for m in ws.json), "error notice with details")
    e.studio.comfy.up = True

    # ---- edit with nothing to edit; images off
    e.studio.last_id = None
    await s.handle_text("edit the picture so it's brighter")
    await asyncio.wait_for(s.turn.task, 10)
    ok("don't have a picture" in [m["text"] for m in ws.of("reply")][-1] and not e.studio.busy(), "edit with no image: explained, no job")
    config.IMAGE_ENABLED = False
    calls = e.llm.calls
    await s.handle_text("make me an image of a cat")
    await asyncio.wait_for(s.turn.task, 10)
    ok(e.llm.calls == calls + 1 and not e.studio.busy(), "Images off: request goes to the chat model")
    config.IMAGE_ENABLED = True

    # ---- cancel button before the hand-off (rewrite stage)
    order.clear()
    slow = asyncio.Event()

    async def slow_complete(msgs, **kw):
        order.append("rewrite"); await slow.wait(); return "x" * 40
    e.llm.complete = slow_complete
    await s.handle_text("make an image of a boat")
    await asyncio.wait_for(s.turn.task, 10)
    ok(await wait_for(lambda: e.studio.job and e.studio.job["stage"] == "writing", 5), "job in the rewrite stage")
    ok(await e.studio.cancel("button"), "cancel accepted")
    ok(await wait_for(lambda: not e.studio.busy(), 5), "job gone")
    ok("voice.park" not in order and "comfy.run" not in order, f"never handed off ({order})")
    ok(ws.of("image_failed")[-1]["cancelled"], "card says stopped")
    ok(not await e.studio.cancel("again"), "second cancel is a no-op")

    await s.close()
    await loop.run_in_executor(None, e.tts.stop)


def lead_silence_patch():
    """Turbo onset fix: silence tokens go in front of the speech tokens, and the
    first-render timing wrapper must not strip the patch off again."""
    import types, numpy as np
    class Tn(np.ndarray):
        device = "cpu"
        def dim(self): return self.ndim
    tn = lambda a: np.asarray(a).view(Tn)
    fake_torch = types.ModuleType("torch")
    fake_torch.full = lambda shape, v, dtype=None, device=None: tn(np.full(shape, v, dtype=dtype))
    fake_torch.cat = lambda xs, dim=0: tn(np.concatenate([np.asarray(x) for x in xs], axis=dim))
    fake_torch.inference_mode = lambda: __import__("contextlib").nullcontext()
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, synchronize=lambda: None)
    const = types.ModuleType("chatterbox.models.s3gen.const"); const.S3GEN_SIL = 4299
    saved = {k: sys.modules.get(k) for k in ("torch", "chatterbox", "chatterbox.models", "chatterbox.models.s3gen", "chatterbox.models.s3gen.const")}
    sys.modules.update({"torch": fake_torch, "chatterbox": types.ModuleType("chatterbox"), "chatterbox.models": types.ModuleType("m"),
                        "chatterbox.models.s3gen": types.ModuleType("s"), "chatterbox.models.s3gen.const": const})
    try:
        from ora import tts_worker as W
        seen = []
        class S3:
            def inference(self, speech_tokens=None, **kw):
                seen.append(np.asarray(speech_tokens).tolist()); return "wav"
        class Model:
            def __init__(self): self.s3gen = S3()
            def generate(self, text, **kw): return self.s3gen.inference(speech_tokens=tn(np.array([11, 12], np.int64)), ref_dict=None)
        logs = []
        class Evt:
            def send(self, m): logs.append(m)
        e = W.Engine("turbo", "cpu", Evt()); e.model = Model()
        W._LEAD_SIL_TOKENS = 3
        e._lead_silence()
        e.model.generate("x")
        ok(seen[-1] == [4299, 4299, 4299, 11, 12], f"turbo: 3 silence tokens before speech ({seen[-1]})")
        e._first_gen_done = False
        e._timed_first_generate("x", {})                 # wraps + unwraps s3gen.inference for timing
        e.model.generate("x")
        ok(seen[-1] == [4299, 4299, 4299, 11, 12], "patch survives the first-render timing wrapper")
        c = W.Engine("classic", "cpu", Evt()); c.model = Model(); c._lead_silence(); c.model.generate("x")
        ok(seen[-1] == [11, 12], "classic engine untouched")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class TI_vad:
    def load(self): pass
    def reset(self): pass
    def prob(self, f): return 0.0


def main():
    unit()
    with tempfile.TemporaryDirectory() as d:
        saved = config.ROOT
        try:
            asyncio.run(session_flow(Path(d)))
        finally:
            config.ROOT = saved
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
