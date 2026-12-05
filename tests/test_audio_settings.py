"""A9 headless — Tune › Audio keys persist in settings.json and survive a restart. `python tests/test_audio_settings.py`"""
from __future__ import annotations
import json, sys, tempfile, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for mod in ("httpx",):
    if mod not in sys.modules:
        try: __import__(mod)
        except Exception: sys.modules[mod] = types.ModuleType(mod)
from ora import config, settings  # noqa: E402

PASS = FAIL = 0
def ok(c, n):
    global PASS, FAIL
    if c: PASS += 1; print(f"  ok   {n}")
    else: FAIL += 1; print(f"  FAIL {n}")

KEYS = ["audio_input_id", "audio_input_label", "audio_output_id", "audio_output_label"]
ok(all(k in settings.SCHEMA and settings.SCHEMA[k]["type"] == "device" and settings.SCHEMA[k]["section"] == "audio" for k in KEYS), "4 device keys in the audio section")
ok(all(settings.defaults()[k] == "" for k in KEYS), "defaults are '' (Windows default)")
pay = settings.schema_payload()
ok(("audio", "Audio") in [tuple(x) for x in pay["sections"]] and [k for k in KEYS if any(f["key"] == k for f in pay["fields"])] == KEYS, "schema payload carries the section + fields to the browser")

tmp = Path(tempfile.mkdtemp()) / "settings.json"
real = settings.PATH
settings.PATH = tmp
try:
    YETI = "Microphone (Yeti Stereo Microphone) (b58e:9e84)"
    applied, effects = settings.apply({"audio_input_id": "a1b2" * 16, "audio_input_label": YETI,
                                       "audio_output_id": "c3d4" * 16, "audio_output_label": "Studio Monitors (Focusrite USB Audio)"})
    ok(len(applied) == 4 and not effects, "apply: all 4 accepted, no engine side effect (browser-only)")
    disk = json.loads(tmp.read_text(encoding="utf-8"))
    ok(disk["audio_input_label"] == YETI and disk["audio_output_id"] == "c3d4" * 16, "written to settings.json")
    for k in KEYS: setattr(config, settings.SCHEMA[k]["attr"], "")          # simulate a fresh process
    settings.load()
    ok(config.AUDIO_INPUT_LABEL == YETI and config.AUDIO_OUTPUT_ID == "c3d4" * 16, "restart: load() restores the choice")
    a, _ = settings.apply({"audio_input_label": "x" * 2000})
    ok(len(a["audio_input_label"]) == 512, "oversized label clipped to 512 chars")
    a, _ = settings.apply({"audio_output_id": None})
    ok(config.AUDIO_OUTPUT_ID == "", "None → '' (back to Windows default)")
finally:
    settings.PATH = real
    for k in KEYS: setattr(config, settings.SCHEMA[k]["attr"], "")
print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
