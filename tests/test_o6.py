"""O6 real-run fixes (2026-10-10): live-brain pick, extra-model warning, noisy
loggers held at the handler, empty-text errors named. Run:
PYTHONPATH=$HOME/stubs python3 tests/test_o6.py"""
import asyncio, logging, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ora import config, llm as llm_mod, log as ora_log

fails = 0
def ok(c, m):
    global fails
    print(("PASS " if c else "FAIL ") + m)
    fails += 0 if c else 1

L = llm_mod.LmStudio() if hasattr(llm_mod, "LmStudio") else None
assert L is not None, "LmStudio class"
L.pin = ""; config.LLM_MODEL = ""

# the 2026-10-10 case: nothing loaded, 14B coder listed first
L._loaded = []; L._models = ["qwen2.5-coder-14b-instruct-uncensored", "text-embedding-nomic-embed-text-v1.5",
                             "meta-llama-3.1-8b-instruct-abliterated", "qwen/qwen3.5-9b"]
ok(L.model() == "qwen/qwen3.5-9b", f"nothing loaded → approved 9B, not the 14B ({L.model()})")
L._models = ["qwen2.5-coder-14b-instruct-uncensored", "meta-llama-3.1-8b-instruct-abliterated"]
ok(L.model() == "meta-llama-3.1-8b-instruct-abliterated", "no 9B downloaded → Llama 8B")
L._models = ["qwen2.5-coder-14b-instruct-uncensored", "text-embedding-x", "mistral-7b-instruct"]
ok(L.model() == "mistral-7b-instruct", "no preferred → first that fits (skips 14B + embedding)")
L._models = ["qwen2.5-coder-14b-instruct-uncensored", "gemma-27b"]
ok(L.model() == "qwen2.5-coder-14b-instruct-uncensored", "only big ones → first (boot still warns)")
# both loaded (16:30 state): 14B first in LM Studio's list
L._loaded = ["qwen2.5-coder-14b-instruct-uncensored", "qwen/qwen3.5-9b"]
ok(L.model() == "qwen/qwen3.5-9b", "14B + 9B loaded → 9B")
ok(L.extra_loaded() == ["qwen2.5-coder-14b-instruct-uncensored"], "the 14B is reported as extra")
L._loaded = ["some-custom-8b"]
ok(L.model() == "some-custom-8b" and L.extra_loaded() == [], "a single loaded model he chose wins")
config.LLM_MODEL = "pinned-by-settings"
ok(L.model() == "pinned-by-settings", "Tune › Brain model still overrides"); config.LLM_MODEL = ""
L.pin = "work-35b-a3b"; ok(L.model() == "work-35b-a3b", "work-mode pin still overrides"); L.pin = ""

# probe() against a fake /api/v0/models
class R:
    def __init__(self, data): self.status_code = 200; self._d = data
    def json(self): return {"data": self._d}
    def raise_for_status(self): pass
class C:
    def __init__(self, data): self.data = data
    async def get(self, url, timeout=None): return R(self.data)
data = [{"id": "qwen2.5-coder-14b-instruct-uncensored", "type": "llm", "state": "loaded"},
        {"id": "qwen/qwen3.5-9b", "type": "llm", "state": "loaded"},
        {"id": "text-embedding-nomic", "type": "embeddings", "state": "loaded"}]
L.client = lambda: C(data)
st = asyncio.run(L.probe())
ok(st["model"] == "qwen/qwen3.5-9b", f"probe picks the 9B: {st['model']}")
ok(st["extra"] == ["qwen2.5-coder-14b-instruct-uncensored"] and "eject it" in st["warning"], f"probe warns: {st['warning']}")
L.client = lambda: C([{"id": "qwen/qwen3.5-9b", "type": "llm", "state": "loaded"}])
st = asyncio.run(L.probe())
ok(st["extra"] == [] and st["warning"] == "", "one model → no warning")

# 2026-10-10 19:05: LM Studio reports Qwen 3.5 as type "vlm" — it was skipped, ORA asked for Llama
vdata = [{"id": "qwen/qwen3.5-9b", "type": "vlm", "state": "loaded"},
         {"id": "meta-llama-3.1-8b-instruct-abliterated", "type": "llm", "state": "not-loaded"},
         {"id": "qwen/qwen3.5-35b-a3b", "type": "vlm", "state": "not-loaded"},
         {"id": "text-embedding-nomic-embed-text-v1.5", "type": "embeddings", "state": "not-loaded"}]
L.client = lambda: C(vdata)
st = asyncio.run(L.probe())
ok(st["model"] == "qwen/qwen3.5-9b" and st["loaded"] == ["qwen/qwen3.5-9b"], f"vlm 9B seen as loaded and used: {st['model']}")
ok("qwen/qwen3.5-35b-a3b" in st["models"] and "text-embedding-nomic-embed-text-v1.5" not in st["models"], "vlm 35B listed, embeddings not")
class R1(R):
    def json(self): return {"models": self._d}
class C1:
    def __init__(self, d): self.d = d
    async def get(self, url, timeout=None): return R1(self.d)
L.client = lambda: C1([{"key": "qwen/qwen3.5-35b-a3b", "type": "vlm", "loaded_instances": []},
                       {"key": "qwen/qwen3.5-9b", "type": "vlm", "loaded_instances": [{"id": "i1", "config": {}}]},
                       {"key": "nomic", "type": "embedding", "loaded_instances": []}])
dl = asyncio.run(L.downloaded()); li = asyncio.run(L.loaded_instances())
ok(dl is not None and {d["key"] for d in dl} == {"qwen/qwen3.5-35b-a3b", "qwen/qwen3.5-9b"}, f"work mode can find the vlm 35B: {dl}")
ok(li is not None and [x["model"] for x in li] == ["qwen/qwen3.5-9b"], f"loaded_instances sees the vlm 9B: {li}")

# noise filter
f = ora_log._NoiseFilter()
mk = lambda n, lv: logging.LogRecord(n, lv, __file__, 1, "x", None, None)
ok(not f.filter(mk("speechbrain.utils.fetching", logging.INFO)), "speechbrain INFO dropped")
ok(f.filter(mk("speechbrain.utils.fetching", logging.WARNING)), "speechbrain WARNING kept")
ok(f.filter(mk("ora.session", logging.INFO)), "ora INFO kept")
ok(f.filter(mk("speechbrainx", logging.INFO)), "prefix match is by dotted name only")

# advisor: extra-model notice once per change
from ora import advisor as adv
class E: pass
e = E(); e.llm = L; e.stt = type("S", (), {"device": "cuda"})()
a = adv.Advisor(e); a.work_mode = lambda: False; a.last_model_id = "qwen/qwen3.5-9b"
got = []
class Lis:
    async def notice(self, t, lv="info"): got.append((lv, t))
a.listeners = [Lis()]
seq = [data, data, [{"id": "qwen/qwen3.5-9b", "type": "llm", "state": "loaded"}]]
async def run_watch():
    orig = asyncio.sleep
    n = {"i": 0}
    async def fast(_):
        if n["i"] >= len(seq): raise asyncio.CancelledError
        L.client = (lambda d: (lambda: C(d)))(seq[n["i"]]); n["i"] += 1
        await orig(0)
    adv.asyncio.sleep = fast
    try:
        await a.watch()
    except asyncio.CancelledError:
        pass
    finally:
        adv.asyncio.sleep = orig
asyncio.run(run_watch())
ok(len(got) == 1 and got[0][0] == "warn" and "qwen2.5-coder-14b" in got[0][1], f"one notice for the extra model: {got}")

print(f"\n{'ALL PASS' if not fails else str(fails) + ' FAILED'}")
sys.exit(1 if fails else 0)
