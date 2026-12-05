"""A18 R0 — is Ollama a good brain for ORA? Run with ORA CLOSED (~3–4 min).

1. Ollama: running? (started with ORA's own ensure_running if not, timed) ·
   version · models · /api/show capabilities of the live 9B.
2. The same 9B on LM Studio and on Ollama, same 6 ORA-like prompts (his real
   system prompt + profile + recent episodes + the ask_claude tool + the tail
   of the last conversation), 2 rounds: load ms, first token p50, tok/s,
   prompt tokens. Thinking check: no thinking text on Ollama, first token
   not delayed by it.
3. One picture (a generated test card: a word on a coloured background) on
   both backends → answer checked.
4. ask_claude tool call + episode json_schema smoke, both backends.
5. Work model (qwen3.6:35b, if pulled): load → first token, tok/s, how much
   of it sits on the GPU (/api/ps size_vram) — think off, then think on.

Leaves things as it found them: Ollama ends with nothing loaded; LM Studio
gets back what it had loaded (or the 9B, if it had nothing — ORA still runs
on LM Studio until A18 R1).

Gate: Ollama first token p50 ≤ LM Studio + 20 % · no thinking · picture right.
Output: console + logs/ollama_check.txt (test card in logs/ollama_check/).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ora import config, episodes, escalate, memory, ollama, settings  # noqa: E402

REPORT = ROOT / "logs" / "ollama_check.txt"
PIC_DIR = ROOT / "logs" / "ollama_check"

PROMPTS = [
    "Hey ORA, how's it going?",
    "Give me one quick tip for sleeping better.",
    "What's the capital of Australia?",
    "Tell me a short joke.",
    "Explain how a capacitor works in one sentence.",
    "What should I clean up in the shop this weekend?",
]
CARD_WORD, CARD_COLOUR, CARD_RGB = "LANTERN", "blue", (28, 84, 196)
CARD_Q = ("Read this card. Reply with only the word written on it and the background colour, "
          "in the form: WORD, colour")
TOOL_Q = "Who won the Cowboys game last night, and what was the final score?"
WORK_Q = ("Write a Python function that returns the n-th Fibonacci number iteratively, "
          "with a short docstring. Code only.")
FAKE_TURNS = [
    {"user": "Remind me what torque the roadster lug nuts take.", "assistant": "You told me 100 foot-pounds."},
    {"user": "Good. I'll rotate the tires Saturday morning.", "assistant": "Saturday morning it is."},
    {"user": "Remember I want to order a new floor jack too.", "assistant": "Saved: order a new floor jack."},
]
GATE_SLACK = 1.20
TURNS = ROOT / "logs" / "metrics" / "turns.jsonl"
THINK_FIX = "2026-10-12 17:00"      # LM Studio thinking switched off (STATE A13 S3) — older ttft is not comparable

_lines: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    _lines.append(msg)


def p50(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs)) if xs else None


def fmt(v, unit=""):
    return "—" if v is None else f"{v}{unit}"


# ================================================================ inputs ====
def ora_messages(user: str) -> tuple[list[dict], list]:
    """What session.py sends on a normal local turn (minus the per-turn recall note / clock)."""
    system = memory.compose_system_prompt() + "\n\n" + escalate.TOOL_HINT
    hist = [{"role": m["role"], "content": m["content"]} for m in memory.seed_history()][-8:]
    return [{"role": "system", "content": system}] + hist + [{"role": "user", "content": user}], [escalate.TOOL]


def make_card() -> tuple[str, Path]:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (768, 432), CARD_RGB)
    d = ImageDraw.Draw(im)
    font = None
    for f in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(f, 130)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=130)
        except TypeError:
            font = ImageFont.load_default()
    box = d.textbbox((0, 0), CARD_WORD, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    d.text(((768 - w) / 2 - box[0], (432 - h) / 2 - box[1]), CARD_WORD, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    PIC_DIR.mkdir(parents=True, exist_ok=True)
    path = PIC_DIR / "card.jpg"
    path.write_bytes(buf.getvalue())
    return base64.b64encode(buf.getvalue()).decode("ascii"), path


def card_right(text: str) -> bool:
    t = (text or "").lower()
    return CARD_WORD.lower() in t and CARD_COLOUR in t


# ============================================================ LM Studio ====
class LmStudio:
    name = "LM Studio"

    def __init__(self, c: httpx.Client):
        self.c = c
        root = config.LLM_BASE_URL.rstrip("/")
        self.root = root[:-3] if root.endswith("/v1") else root
        self.model = ""

    def models(self) -> list[dict] | None:
        try:
            r = self.c.get(f"{self.root}/api/v1/models", timeout=5)
        except Exception:
            return None
        if r.status_code != 200:
            return None
        return [m for m in r.json().get("models", []) if m.get("type", "llm") in ("llm", "vlm") and m.get("key")]

    def instances(self) -> list[dict]:
        out = []
        for m in self.models() or []:
            for i in m.get("loaded_instances") or []:
                cfg = i.get("config") or {}
                out.append({"model": m["key"], "instance_id": i.get("id", ""),
                            "context_length": cfg.get("context_length"), "flash_attention": cfg.get("flash_attention")})
        return out

    def unload_all(self) -> list[dict]:
        inst = self.instances()
        for i in inst:
            try:
                self.c.post(f"{self.root}/api/v1/models/unload", json={"instance_id": i["instance_id"]}, timeout=30)
            except Exception as exc:
                say(f"  LM Studio unload {i['model']} failed: {exc}")
        return inst

    def load(self, model: str, ctx: int | None = None, fa=None) -> tuple[bool, float, str]:
        body: dict = {"model": model}
        if ctx:
            body["context_length"] = int(ctx)
        if fa is not None:
            body["flash_attention"] = bool(fa)
        t0 = time.perf_counter()
        try:
            r = self.c.post(f"{self.root}/api/v1/models/load", json=body, timeout=300)
            ms = (time.perf_counter() - t0) * 1000
            return r.status_code == 200, ms, "" if r.status_code == 200 else f"{r.status_code}: {r.text[:160]}"
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000, str(exc)[:160] or type(exc).__name__

    def ask(self, messages, *, tools=None, image_b64=None, max_tokens=None, schema=None, temperature=None) -> dict:
        if image_b64:
            messages = messages[:-1] + [{"role": "user", "content": [
                {"type": "text", "text": messages[-1]["content"]},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]}]
        body = {"model": self.model, "messages": messages, "stream": True,
                "max_tokens": max_tokens or config.LLM_MAX_TOKENS,
                "temperature": config.LLM_TEMPERATURE if temperature is None else temperature,
                "stream_options": {"include_usage": True}}
        if config.LLM_TTL_S:
            body["ttl"] = int(config.LLM_TTL_S)
        if tools:
            body["tools"], body["tool_choice"] = tools, "auto"
        if schema:
            body["response_format"] = schema
        res = new_result()
        t0 = time.perf_counter()
        calls: dict[int, dict] = {}
        try:
            with self.c.stream("POST", f"{self.root}/v1/chat/completions", json=body, timeout=180) as r:
                if r.status_code != 200:
                    res["error"] = f"HTTP {r.status_code}: {r.read().decode('utf-8', 'replace')[:200]}"
                    return res
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        continue                 # read to the end so the connection is reused
                    try:
                        j = json.loads(data)
                    except ValueError:
                        continue
                    if j.get("usage"):
                        res["prompt_tok"] = j["usage"].get("prompt_tokens")
                        res["out_tok"] = j["usage"].get("completion_tokens")
                    for ch in j.get("choices") or []:
                        dl = ch.get("delta") or {}
                        why = dl.get("reasoning_content") or dl.get("reasoning")
                        if why:
                            res["think_chars"] += len(why)
                            mark(res, t0, "first_any")
                        if dl.get("content"):
                            mark(res, t0, "first_any")
                            mark(res, t0, "first")
                            res["text"] += dl["content"]
                        for tc in dl.get("tool_calls") or []:
                            mark(res, t0, "first_any")
                            mark(res, t0, "first")
                            c = calls.setdefault(int(tc.get("index", 0) or 0), {"name": "", "args": ""})
                            fn = tc.get("function") or {}
                            c["name"] = c["name"] or fn.get("name") or ""
                            c["args"] += fn.get("arguments") or ""
                        if ch.get("finish_reason"):
                            res["finish"] = ch["finish_reason"]
        except Exception as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"[:200]
        res["total_ms"] = round((time.perf_counter() - t0) * 1000)
        res["tools"] = [(c["name"], c["args"]) for _, c in sorted(calls.items())]
        if res["out_tok"] and res["first"] is not None and res["total_ms"] > res["first"]:
            res["tps"] = round(res["out_tok"] / ((res["total_ms"] - res["first"]) / 1000), 1)
        return finish(res)


# =============================================================== Ollama ====
class Ollama:
    name = "Ollama"

    def __init__(self, c: httpx.Client):
        self.c = c
        self.root = ollama.base_url()
        self.model = ""
        self.caps: dict[str, list] = {}
        self.ctx = int(config.OLLAMA_CTX)

    def tags(self) -> list[dict]:
        r = self.c.get(f"{self.root}/api/tags", timeout=10)
        r.raise_for_status()
        return r.json().get("models", [])

    def ps(self) -> list[dict]:
        try:
            r = self.c.get(f"{self.root}/api/ps", timeout=5)
            return r.json().get("models", []) if r.status_code == 200 else []
        except Exception:
            return []

    def show(self, model: str) -> dict:
        r = self.c.post(f"{self.root}/api/show", json={"model": model}, timeout=15)
        r.raise_for_status()
        j = r.json()
        self.caps[model] = j.get("capabilities") or []
        return j

    def load(self, model: str, ctx: int) -> tuple[bool, float, str, dict]:
        t0 = time.perf_counter()
        try:
            r = self.c.post(f"{self.root}/api/generate", json={"model": model, "keep_alive": -1,
                                                               "options": {"num_ctx": int(ctx)}}, timeout=600)
            ms = (time.perf_counter() - t0) * 1000
            if r.status_code != 200:
                return False, ms, f"{r.status_code}: {r.text[:160]}", {}
            return True, ms, "", r.json()
        except Exception as exc:
            return False, (time.perf_counter() - t0) * 1000, str(exc)[:160] or type(exc).__name__, {}

    def unload(self, model: str) -> None:
        try:
            self.c.post(f"{self.root}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except Exception as exc:
            say(f"  Ollama unload {model} failed: {exc}")
        for _ in range(40):                       # wait until it's really gone (VRAM back)
            if not any(m.get("name") == model or m.get("model") == model for m in self.ps()):
                return
            time.sleep(0.25)

    def unload_all(self) -> list[str]:
        names = [m.get("name") or m.get("model") for m in self.ps()]
        for n in names:
            self.unload(n)
        return names

    def ask(self, messages, *, tools=None, image_b64=None, max_tokens=None, schema=None,
            temperature=None, think=False, ctx=None) -> dict:
        msgs = [dict(m) for m in messages]
        if image_b64:
            msgs[-1]["images"] = [image_b64]
        body = {"model": self.model, "messages": msgs, "stream": True, "keep_alive": -1,
                "options": {"num_ctx": int(ctx or self.ctx), "num_predict": int(max_tokens or config.LLM_MAX_TOKENS),
                            "temperature": config.LLM_TEMPERATURE if temperature is None else temperature}}
        if "thinking" in self.caps.get(self.model, []):
            body["think"] = bool(think)          # only thinking models take the field
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema["json_schema"]["schema"]
        res = new_result()
        res["sent_think"] = body.get("think")
        t0 = time.perf_counter()
        try:
            with self.c.stream("POST", f"{self.root}/api/chat", json=body, timeout=600) as r:
                if r.status_code != 200:
                    res["error"] = f"HTTP {r.status_code}: {r.read().decode('utf-8', 'replace')[:200]}"
                    return res
                for line in r.iter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    if j.get("error"):
                        res["error"] = str(j["error"])[:200]
                    m = j.get("message") or {}
                    if m.get("thinking"):
                        res["think_chars"] += len(m["thinking"])
                        mark(res, t0, "first_any")
                    if m.get("content"):
                        mark(res, t0, "first_any")
                        mark(res, t0, "first")
                        res["text"] += m["content"]
                    for tc in m.get("tool_calls") or []:
                        mark(res, t0, "first_any")
                        mark(res, t0, "first")
                        fn = tc.get("function") or {}
                        args = fn.get("arguments")
                        res["tools"].append((fn.get("name", ""), args if isinstance(args, str) else json.dumps(args)))
                    if j.get("done"):
                        res["finish"] = j.get("done_reason") or "stop"
                        res["prompt_tok"] = j.get("prompt_eval_count")
                        res["out_tok"] = j.get("eval_count")
                        if j.get("eval_count") and j.get("eval_duration"):
                            res["tps"] = round(j["eval_count"] / (j["eval_duration"] / 1e9), 1)
                        if j.get("load_duration"):
                            res["load_ms"] = round(j["load_duration"] / 1e6)
                        # no break: read to the end so the connection is reused (R0 finding)
        except Exception as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"[:200]
        res["total_ms"] = round((time.perf_counter() - t0) * 1000)
        return finish(res)


# ============================================================== results ====
def new_result() -> dict:
    return {"first": None, "first_any": None, "total_ms": None, "text": "", "think_chars": 0, "prompt_tok": None,
            "out_tok": None, "tps": None, "finish": "", "tools": [], "error": None, "load_ms": None,
            "think_tag": False}


def mark(res: dict, t0: float, key: str) -> None:
    if res[key] is None:
        res[key] = round((time.perf_counter() - t0) * 1000)


def finish(res: dict) -> dict:
    res["think_tag"] = "<think" in res["text"].lower()
    return res


def line_for(label: str, r: dict) -> str:
    if r["error"]:
        return f"  {label:<26} FAILED {r['error']}"
    extra = ""
    if r["think_chars"]:
        extra += f" · THINKING {r['think_chars']} chars (first output {r['first_any']} ms)"
    if r["think_tag"]:
        extra += " · <think> IN TEXT"
    if r["tools"]:
        extra += f" · tool {r['tools'][0][0]}"
    return (f"  {label:<26} first {fmt(r['first'], ' ms'):>8} · total {fmt(r['total_ms'], ' ms'):>8} · "
            f"prompt {fmt(r['prompt_tok']):>5} tok · out {fmt(r['out_tok']):>4} · {fmt(r['tps'], ' tok/s')}"
            f" · {r['finish'] or '?'}{extra}")


def short(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n] + "…"


# ================================================================ phases ====
def chat_round(be, label: str, rounds: int) -> dict:
    """1 cold call (not counted) + rounds × PROMPTS. Returns the numbers."""
    msgs, tools = ora_messages("Hi.")
    say(f"  system prompt {len(msgs[0]['content'])} chars · {len(msgs) - 2} history message(s) · ask_claude tool on")
    cold = be.ask(msgs, tools=tools)
    say(line_for("cold first call", cold))
    rows = []
    for rnd in range(rounds):
        for q in PROMPTS:
            m, t = ora_messages(q)
            r = be.ask(m, tools=t)
            rows.append(r)
            say(line_for(f"r{rnd + 1} {q[:22]}", r))
            if rnd == 0:
                say(f"  {'':<26} → {short(r['text']) or (r['tools'][0] if r['tools'] else '')}")
    ok_rows = [r for r in rows if not r["error"]]
    out = {"cold": cold, "first_p50": p50([r["first"] for r in ok_rows]),
           "first_max": max((r["first"] for r in ok_rows if r["first"] is not None), default=None),
           "tps_p50": p50([r["tps"] for r in ok_rows]), "prompt_max": max((r["prompt_tok"] or 0 for r in ok_rows), default=0),
           "think": sum(r["think_chars"] for r in rows) + cold["think_chars"],
           "think_tag": any(r["think_tag"] for r in rows + [cold]),
           "lag": p50([(r["first"] - r["first_any"]) for r in ok_rows if r["first"] is not None and r["first_any"] is not None]),
           "errors": len(rows) - len(ok_rows), "n": len(rows)}
    say(f"  {label}: first token p50 {fmt(out['first_p50'], ' ms')} (max {fmt(out['first_max'], ' ms')}) · "
        f"{fmt(out['tps_p50'], ' tok/s')} · biggest prompt {out['prompt_max']} tok · thinking {out['think']} chars · "
        f"errors {out['errors']}/{out['n']}")
    return out


def picture(be, b64: str) -> dict:
    r = be.ask([{"role": "user", "content": CARD_Q}], image_b64=b64, max_tokens=40, temperature=0.1)
    r["right"] = (not r["error"]) and card_right(r["text"])
    say(line_for("test card", r))
    say(f"  {'':<26} → {short(r['text'])!r} — {'RIGHT' if r['right'] else 'WRONG'} (want {CARD_WORD}, {CARD_COLOUR})")
    return r


def tool_and_json(be) -> dict:
    sysmsg = config.SYSTEM_PROMPT + "\n\n" + escalate.TOOL_HINT
    r = be.ask([{"role": "system", "content": sysmsg}, {"role": "user", "content": TOOL_Q}], tools=[escalate.TOOL])
    tool_ok = False
    if r["tools"]:
        name, args = r["tools"][0]
        try:
            a = json.loads(args) if isinstance(args, str) else args
            tool_ok = name == escalate.TOOL_NAME and isinstance(a, dict) and bool(a.get("question"))
        except ValueError:
            tool_ok = False
        say(line_for("ask_claude tool", r))
        say(f"  {'':<26} → {name}({short(args, 120)}) — {'OK' if tool_ok else 'BAD SHAPE'}")
    else:
        say(line_for("ask_claude tool", r))
        say(f"  {'':<26} → no tool call, answered: {short(r['text'])!r}")
    sp = (episodes.SYSTEM.replace("SECTIONS", ", ".join(episodes.profile.LEARNABLE))
          .replace("LEARNEDMAX", str(int(getattr(config, "EPISODE_LEARNED_MAX", 8)))))
    j = be.ask([{"role": "system", "content": sp},
                {"role": "user", "content": "CONVERSATION:\n" + episodes.transcript(FAKE_TURNS, 2000)}],
               schema=episodes.schema(), max_tokens=900, temperature=0.2)
    json_ok, why = False, ""
    try:
        obj = json.loads(j["text"])
        need = episodes.schema()["json_schema"]["schema"]["required"]
        missing = [k for k in need if k not in obj]
        json_ok = not missing and not j["error"]
        why = f"title {obj.get('title')!r}, {len(obj.get('learned') or [])} learned" if json_ok else f"missing {missing}"
    except Exception as exc:
        why = f"unparsable ({type(exc).__name__}) {short(j['text'], 80)!r}"
    say(line_for("episode json_schema", j))
    say(f"  {'':<26} → {'OK' if json_ok else 'BAD'} — {why}")
    return {"tool": tool_ok, "tool_called": bool(r["tools"]), "json": json_ok}


def lms_history(path: Path = None) -> dict | None:
    """LM Studio's live 9B first token from ORA's own turns since the thinking fix.
    ORA's ttft_ms counts from the start of the turn (recall included), so it is
    a little generous to LM Studio."""
    path = path or TURNS
    vals, last = [], ""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            t, m, v = str(r.get("t") or ""), str(r.get("llm") or "").lower(), r.get("ttft_ms")
            if "qwen3.5-9b" in m and isinstance(v, (int, float)) and v >= 50 and t >= THINK_FIX:
                vals.append(v)
                last = max(last, t)
    except OSError:
        return None
    if len(vals) < 20:
        return None
    return {"p50": round(statistics.median(vals)), "n": len(vals), "last": last[:10]}


def pick_ollama_9b(tags: list[dict]) -> str:
    names = [t.get("name") or t.get("model") for t in tags]
    if config.OLLAMA_MODEL and config.OLLAMA_MODEL in names:
        return config.OLLAMA_MODEL
    for want in config.OLLAMA_PREFER:
        for n in names:
            if want.lower() in n.lower():
                return n
    for n in names:
        if "qwen3.5" in n.lower() and "9b" in n.lower():
            return n
    return ""


def pick_lms_9b(models: list[dict]) -> str:
    keys = [m["key"] for m in models]
    if config.LLM_MODEL and config.LLM_MODEL in keys:
        return config.LLM_MODEL
    for want in config.LLM_PREFER[:1]:
        for k in keys:
            if want.lower() in k.lower():
                return k
    return ""


def gb(n) -> str:
    return "—" if not n else f"{n / 1e9:.1f} GB"


def work_model(ol: Ollama, tags: list[dict], live: str) -> dict | None:
    names = [t.get("name") or t.get("model") for t in tags]
    want = str(config.OLLAMA_WORK_MODEL).lower()
    name = next((n for n in names if want in n.lower()), "") or next(
        (n for n in names if "qwen3.6" in n.lower() and "35b" in n.lower()), "")
    if not name:
        say(f"  {config.OLLAMA_WORK_MODEL} isn't pulled — skipped (in a terminal: ollama pull {config.OLLAMA_WORK_MODEL})")
        return None
    say(f"  model: {name}")
    t0 = time.perf_counter()
    if live:
        ol.unload(live)
    say(f"  9B unloaded in {round((time.perf_counter() - t0) * 1000)} ms")
    try:
        show = ol.show(name)
        say(f"  capabilities: {', '.join(ol.caps.get(name, [])) or '?'} · "
            f"{(show.get('details') or {}).get('parameter_size', '?')} {(show.get('details') or {}).get('quantization_level', '')}")
    except Exception as exc:
        say(f"  /api/show failed: {exc}")
    ok, ms, err, _ = ol.load(name, int(config.WORK_CONTEXT))
    if not ok:
        say(f"  load FAILED after {ms:.0f} ms: {err}")
        return {"ok": False}
    ps = next((m for m in ol.ps() if (m.get("name") or m.get("model")) == name), {})
    size, vram = ps.get("size") or 0, ps.get("size_vram") or 0
    gpu = round(100 * vram / size) if size else None
    say(f"  loaded in {ms:.0f} ms (ctx {config.WORK_CONTEXT}) · {gb(size)} total, {gb(vram)} on the GPU"
        f" ({fmt(gpu, ' %')}) · CPU {gb(size - vram)}")
    ol.model = name
    out = {"ok": True, "load_ms": round(ms), "gpu_pct": gpu}
    for think in (False, True):
        if think and "thinking" not in ol.caps.get(name, []):
            say("  think on: model has no thinking capability — skipped")
            continue
        r = ol.ask([{"role": "user", "content": WORK_Q}], max_tokens=2000 if think else 600,
                   temperature=0.3, think=think, ctx=int(config.WORK_CONTEXT))
        say(line_for(f"work think {'on' if think else 'off'}", r))
        if not r["error"]:
            code_ok = "def " in r["text"]
            say(f"  {'':<26} → {len(r['text'])} chars of reply, {'has code' if code_ok else 'NO CODE'}"
                + (f", {r['think_chars']} chars of thinking" if r["think_chars"] else ""))
        out[f"think_{think}"] = r
    t0 = time.perf_counter()
    ol.unload(name)
    say(f"  35B unloaded in {round((time.perf_counter() - t0) * 1000)} ms")
    return out


# ================================================================== main ====
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--no-work", action="store_true", help="skip the 35B work-model step")
    a = ap.parse_args()

    settings.load()
    say(f"A18 R0 — Ollama vs LM Studio — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    c = httpx.Client(timeout=httpx.Timeout(connect=3.0, read=600.0, write=30.0, pool=10.0))
    try:
        c.get(f"http://{config.HOST}:{config.PORT}/", timeout=1.5)
        say(f"ORA is running on {config.HOST}:{config.PORT} — close it (it holds the GPU and LM Studio) and run this again.")
        return 2
    except Exception:
        pass

    # ---------------------------------------------------------------- 1
    say("")
    say("1. Ollama")
    er = ollama.ensure_running(client=c)
    if er["running_before"]:
        say(f"  already running (v{er['version']}) — answered in {er['ms']:.0f} ms; left as it is")
    elif er["ok"]:
        say(f"  wasn't running → ORA started {er['exe']} serve: answering after {er['ms']:.0f} ms (v{er['version']})")
    else:
        say(f"  NOT RUNNING — {er['error']} ({er['ms']:.0f} ms)")
        return 2
    port = ollama.base_url().rsplit(":", 1)[-1]
    for host in ("localhost", "127.0.0.1"):
        t0 = time.perf_counter()
        try:
            with httpx.Client() as fresh:
                fresh.get(f"http://{host}:{port}/api/version", timeout=5)
            say(f"  new connection via {host:<9} {round((time.perf_counter() - t0) * 1000):>5} ms")
        except Exception as exc:
            say(f"  new connection via {host:<9} FAILED {type(exc).__name__}")
    say(f"  ORA will use {ollama.base_url()}")
    ol = Ollama(c)
    tags = ol.tags()
    say(f"  {len(tags)} model(s): " + ", ".join(f"{t.get('name')} {gb(t.get('size'))}" for t in tags))
    live = pick_ollama_9b(tags)
    if not live:
        say("  qwen3.5:9b isn't pulled — in a terminal: ollama pull qwen3.5:9b — then run this again.")
        return 2
    show = ol.show(live)
    det = show.get("details") or {}
    ctx_max = next((v for k, v in (show.get("model_info") or {}).items() if k.endswith(".context_length")), None)
    say(f"  live model: {live} · {det.get('parameter_size', '?')} {det.get('quantization_level', '')} · "
        f"capabilities: {', '.join(ol.caps[live]) or '?'} · trained context {fmt(ctx_max)}")
    if "vision" not in ol.caps[live]:
        say("  ← no 'vision' capability: camera/screen looks (A12) won't work on this model")
    stray = ol.unload_all()
    if stray:
        say(f"  unloaded what Ollama had loaded: {', '.join(stray)}")

    # ---------------------------------------------------------------- 2a LM Studio
    say("")
    say(f"2. Same 9B, both backends — {a.rounds} round(s) × {len(PROMPTS)} ORA-like prompts")
    lm = LmStudio(c)
    lms_models = lm.models()
    lm_res = lm_pic = lm_tj = None
    snapshot: list[dict] = []
    if lms_models is None:
        say("  LM Studio isn't running — speed comparison skipped (start LM Studio's server and run again for the gate)")
    else:
        key = pick_lms_9b(lms_models)
        if not key:
            say(f"  LM Studio has no {config.LLM_PREFER[0]} (it lists: "
                f"{', '.join(m['key'] for m in lms_models) or 'nothing'}) — live side-by-side skipped")
        else:
            snapshot = lm.unload_all()
            say(f"  LM Studio had loaded: {', '.join(i['model'] for i in snapshot) or 'nothing'} — unloaded for the test")
            ok, ms, err = lm.load(key, int(config.OLLAMA_CTX))
            if not ok:
                say(f"  LM Studio load {key} FAILED: {err}")
            else:
                lm.model = key
                say(f"  LM Studio · {key} loaded in {ms:.0f} ms (ctx {config.OLLAMA_CTX})")
                lm_res = chat_round(lm, "LM Studio", a.rounds)
                lm_pic = picture(lm, make_card()[0])
                lm_tj = tool_and_json(lm)
                lm.unload_all()

    # ---------------------------------------------------------------- 2b Ollama
    say("")
    ok, ms, err, j = ol.load(live, ol.ctx)
    if not ok:
        say(f"  Ollama load {live} FAILED: {err}")
        return 1
    ps = next((m for m in ol.ps() if (m.get("name") or m.get("model")) == live), {})
    say(f"  Ollama · {live} loaded in {ms:.0f} ms (ctx {ol.ctx}) · {gb(ps.get('size'))}, "
        f"{gb(ps.get('size_vram'))} on the GPU")
    ol.model = live
    ol_res = chat_round(ol, "Ollama", a.rounds)

    # ---------------------------------------------------------------- 3 / 4
    say("")
    b64, card_path = make_card()
    shown = card_path.relative_to(ROOT) if card_path.is_relative_to(ROOT) else card_path
    say(f"3. Picture — {shown} ({CARD_WORD} on {CARD_COLOUR})")
    if lm_pic:
        say(f"  LM Studio: {'RIGHT' if lm_pic['right'] else 'WRONG'} · first {fmt(lm_pic['first'], ' ms')} · "
            f"prompt {fmt(lm_pic['prompt_tok'])} tok")
    ol_pic = picture(ol, b64)
    say("")
    say("4. ask_claude tool + episode json_schema")
    if lm_tj:
        say(f"  LM Studio: tool {'OK' if lm_tj['tool'] else ('BAD' if lm_tj['tool_called'] else 'not called')} · "
            f"json {'OK' if lm_tj['json'] else 'BAD'}")
    ol_tj = tool_and_json(ol)

    # ---------------------------------------------------------------- 5
    say("")
    say("5. Work model on Ollama")
    wm = None
    if a.no_work:
        say("  skipped (--no-work)")
        ol.unload(live)
    else:
        wm = work_model(ol, tags, live)
        if wm is None:
            ol.unload(live)

    # ---------------------------------------------------------------- restore
    say("")
    say("Put back")
    left = ol.unload_all()
    say(f"  Ollama: nothing loaded{' (unloaded ' + ', '.join(left) + ')' if left else ''} — Ollama itself left running")
    if lms_models is not None:
        if snapshot:
            for i in snapshot:
                ok, ms, err = lm.load(i["model"], i.get("context_length"), i.get("flash_attention"))
                say(f"  LM Studio: {i['model']} loaded back (ctx {fmt(i.get('context_length'))}) in {ms:.0f} ms"
                    + ("" if ok else f" — FAILED {err}"))
        else:
            key = pick_lms_9b(lms_models)
            if key:
                ok, ms, err = lm.load(key)
                say(f"  LM Studio had nothing loaded → loaded {key} so ORA (still on LM Studio until R1) has a brain"
                    + ("" if ok else f" — FAILED {err}"))

    # ---------------------------------------------------------------- gate
    say("")
    say("GATE")
    passed = True
    if lm_res and lm_res["first_p50"] is not None and ol_res["first_p50"] is not None:
        limit = round(lm_res["first_p50"] * GATE_SLACK)
        g = ol_res["first_p50"] <= limit
        passed &= g
        say(f"  {'PASS' if g else 'FAIL'}  first token p50: Ollama {ol_res['first_p50']} ms vs LM Studio "
            f"{lm_res['first_p50']} ms (limit {limit} ms){'' if g else '  ← kill criterion'}")
        say(f"        tok/s p50: Ollama {fmt(ol_res['tps_p50'])} vs LM Studio {fmt(lm_res['tps_p50'])} · "
            f"load: see above")
    elif lms_history() and ol_res["first_p50"] is not None:
        h = lms_history()
        limit = round(h["p50"] * GATE_SLACK)
        g = ol_res["first_p50"] <= limit
        passed &= g
        say(f"  {'PASS' if g else 'FAIL'}  first token p50: Ollama {ol_res['first_p50']} ms vs LM Studio's live ORA turns "
            f"{h['p50']} ms ({h['n']} turns since the thinking fix, last {h['last']}; limit {limit} ms)"
            f"{'' if g else '  ← kill criterion'}")
        say("        (LM Studio has no 9B now, so the baseline is ORA's own log — counted from turn start, "
            "a little generous to LM Studio)")
    else:
        passed = False
        say("  ----  first token: no LM Studio numbers — can't judge the speed gate")
    g = ol_res["think"] == 0 and not ol_res["think_tag"]
    passed &= g
    lag = ol_res["lag"]
    say(f"  {'PASS' if g else 'FAIL'}  thinking off on Ollama: {ol_res['think']} chars of thinking"
        + (", <think> in the text" if ol_res["think_tag"] else "")
        + ("" if not lag else f" · first answer token {lag} ms after first output"))
    g = bool(ol_pic.get("right"))
    passed &= g
    say(f"  {'PASS' if g else 'FAIL'}  picture on Ollama: {short(ol_pic['text'], 60)!r}")
    say(f"  info  tools: Ollama {'OK' if ol_tj['tool'] else ('BAD' if ol_tj['tool_called'] else 'not called')} · "
        f"json_schema: Ollama {'OK' if ol_tj['json'] else 'BAD'}")
    pmax = max(ol_res["prompt_max"], (lm_res or {}).get("prompt_max", 0))
    say(f"  info  biggest prompt {pmax} tok vs OLLAMA_CTX {config.OLLAMA_CTX}"
        + ("  ← over 75 %: raise OLLAMA_CTX" if pmax > 0.75 * config.OLLAMA_CTX else ""))
    if wm and wm.get("ok"):
        on, off = wm.get("think_True"), wm.get("think_False")
        say(f"  info  35B: load {wm['load_ms']} ms · {fmt(wm['gpu_pct'], ' %')} on GPU · think off first "
            f"{fmt(off and off['first'], ' ms')} / {fmt(off and off['tps'], ' tok/s')}"
            + (f" · think on first answer token {fmt(on['first'], ' ms')} ({on['think_chars']} chars thinking)" if on else ""))
    say("")
    say(f"R0 {'PASSED' if passed else 'DID NOT PASS'} — Claude reads this file and decides R1.")
    return 0 if passed else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception as exc:
        import traceback
        say(f"check crashed: {type(exc).__name__}: {exc}")
        say(traceback.format_exc(limit=4))
    finally:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("\n".join(_lines) + "\n", encoding="utf-8")
        print(f"\nreport: {REPORT}")
    sys.exit(code)
