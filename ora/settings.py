"""
The Tune panel's schema and persistence.

settings.json holds only the keys below (old v1 keys are read once for
migration, then dropped on the next save). Every key maps onto one config
attribute; `apply()` writes the value into config and returns which
side-effects the caller has to run (reload TTS voice, restart the TTS worker,
reload STT, or "restart required").
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

from . import config

log = logging.getLogger("ora.settings")

PATH = config.ROOT / "settings.json"
_lock = threading.Lock()

# effect names — the session/app decides what each means
E_NONE = None
E_VOICE = "voice"          # re-condition the TTS voice
E_TTS = "tts"              # restart the TTS worker
E_STT = "stt"              # reload whisper
E_RESTART = "restart"      # takes effect on next launch
E_LLM = "llm"              # rebuild the brain's clients (URL / timeout)
E_BRAIN = "brain"          # A18: switch the brain's backend live (Ollama ⇄ LM Studio)
E_LOG = "log"              # change the log level live

# key: (config attr, type, min, max, effect, section, label, help)
SCHEMA: dict[str, dict[str, Any]] = {
    # ---- appearance (applied client-side; persisted here so every browser agrees)
    "theme":            dict(attr="UI_THEME", type="choice", choices=["ember", "tide", "volt", "kammer"], section="appearance", label="Theme",
                             help="Accent is the only non-state colour. Kammer is the identity theme."),
    "text_size":        dict(attr="UI_TEXT_SIZE", type="int", min=13, max=18, step=1, section="appearance", label="Text size", help="Transcript only. UI stays fixed."),
    "reduced_motion":   dict(attr="UI_REDUCED_MOTION", type="bool", section="appearance", label="Reduce motion"),
    # ---- audio devices (A9: picked in Tune › Audio; the browser owns the devices, this file remembers them)
    "audio_input_id":   dict(attr="AUDIO_INPUT_ID", type="device", section="audio", label="Microphone"),
    "audio_input_label": dict(attr="AUDIO_INPUT_LABEL", type="device", section="audio", label="Microphone name"),
    "audio_output_id":  dict(attr="AUDIO_OUTPUT_ID", type="device", section="audio", label="Speakers"),
    "audio_output_label": dict(attr="AUDIO_OUTPUT_LABEL", type="device", section="audio", label="Speakers name"),
    "camera_id":        dict(attr="CAMERA_ID", type="device", section="audio", label="Camera"),          # A12
    "camera_label":     dict(attr="CAMERA_LABEL", type="device", section="audio", label="Camera name"),
    # ---- voice
    "voice_wav":        dict(attr="TTS_VOICE_WAV", type="voice", effect=E_VOICE, section="voice", label="Voice"),
    "tts_engine":       dict(attr="TTS_ENGINE", type="choice", choices=["turbo", "classic", "fake"], effect=E_TTS, section="voice", label="TTS engine",
                             help="Turbo: fastest — ~0.9 s to first word here, recommended. Classic: ~1.6 s to first word and choppier on long replies, but has Exaggeration. Switching loads in the background with no downtime. Fake: test tone."),
    "tts_temperature":  dict(attr="TTS_TEMPERATURE", type="float", min=0.1, max=1.5, step=0.05, section="voice", label="Variation"),
    "exaggeration":     dict(attr="TTS_EXAGGERATION", type="float", min=0.0, max=1.5, step=0.05, effect=E_VOICE, section="voice", label="Exaggeration", help="Classic engine only."),
    "cfg_weight":       dict(attr="TTS_CFG_WEIGHT", type="float", min=0.0, max=1.0, step=0.05, section="voice", label="Guidance", help="Classic engine only."),
    "tts_tail_trim":    dict(attr="TTS_DROP_LAST_TOKEN", type="bool", effect=E_TTS, section="voice", label="Trim end-of-clause noise",
                             help="Drops the voice model's last sound token, which comes out as a short burst of noise at the end of each phrase. Restarts the voice."),
    "tts_device":       dict(attr="TTS_DEVICE", type="choice", choices=["auto", "cuda", "cpu"], effect=E_TTS, section="voice", label="TTS device"),
    # ---- brain
    "llm_backend":      dict(attr="LLM_BACKEND", type="choice", choices=["ollama", "lmstudio"], effect=E_BRAIN, section="brain", label="Backend",
                             help="Switches live: frees the old model, loads the new. Not during work mode or painting."),
    "ollama_model":     dict(attr="OLLAMA_MODEL", type="str", section="brain", label="Model", backend="ollama",
                             help="Empty = qwen3.5:9b, else the best fit."),
    "llm_model":        dict(attr="LLM_MODEL", type="str", section="brain", label="Model", backend="lmstudio",
                             help="Empty = whatever LM Studio has loaded."),
    "max_tokens":       dict(attr="LLM_MAX_TOKENS", type="int", min=32, max=600, step=8, section="brain", label="Reply length (tokens)"),
    "llm_temperature":  dict(attr="LLM_TEMPERATURE", type="float", min=0.0, max=1.5, step=0.05, section="brain", label="Creativity"),
    "system_prompt":    dict(attr="SYSTEM_PROMPT", type="text", section="brain", label="Personality"),
    "ask_claude":       dict(attr="A7_ENABLED", type="bool", section="brain", label="Ask Claude when stuck",
                             help="The local model can hand hard questions to Claude (cloud, uses your Anthropic key). “Think hard …” always does. Off = everything stays local."),
    "claude_model":     dict(attr="A7_MODEL", type="choice", choices=list(config.CLAUDE_PRICES), section="brain", label="Claude model",
                             help="Priced from the table in config.py; an unknown model is billed at the dearest rate in the ledger."),
    "claude_context":   dict(attr="A7_CONTEXT_TURNS", type="int", min=0, max=12, step=1, section="brain", label="Claude sees (exchanges)",
                             help="How many recent back-and-forths go with the question. Memory files and earlier sessions never leave the PC."),
    "claude_effort":    dict(attr="A7_EFFORT", type="choice", choices=["low", "medium", "high"], section="brain", label="Claude effort",
                             help="How hard Claude thinks before answering. Low = fastest and cheapest, fine for spoken answers; high = slower, for tough problems."),
    "claude_search":    dict(attr="A7_WEB_SEARCH", type="bool", section="brain", label="Claude can search the web",
                             help="On a hand-off Claude looks up anything current (news, results, prices, weather). About a cent per search plus the results it reads; adds 2–5 s when it searches."),
    "claude_search_max": dict(attr="A7_SEARCH_MAX_USES", type="int", min=1, max=5, step=1, section="brain", label="Searches per question"),
    "claude_live":      dict(attr="A7_LIVE_ROUTER", type="bool", section="brain", label="News & live questions go to Claude",
                             help="Questions about news, scores, prices, weather or \u201clatest\u201d skip the local model and go to Claude with web search. Also: if the local model starts with \u201cI can't access current info\u201d, ORA hands off instead of saying it."),
    "claude_cap":       dict(attr="A7_MONTHLY_CAP_USD", type="float", min=0.0, max=100.0, step=1.0, section="brain", label="Claude monthly cap ($)",
                             help="Hard stop for this calendar month, shared with agents. At the cap ORA says so and answers locally. Set the same limit in the Anthropic console."),
    "work_model":       dict(attr="WORK_MODEL", type="str", section="brain", label="Work mode model", backend="lmstudio",
                             help="Say “work mode” to swap to this LM Studio model (text replies, voice paused); “voice mode” to come back. Any part of the model's name, e.g. 35b-a3b."),
    "ollama_work_model": dict(attr="OLLAMA_WORK_MODEL", type="str", section="brain", label="Work mode model", backend="ollama",
                             help="Ollama model for “work mode” (text replies, voice paused). Ollama splits it between GPU and system memory by itself."),
    "work_think":       dict(attr="WORK_THINK", type="bool", section="brain", label="Work mode thinks first", backend="ollama",
                             help="Off is faster: in testing, thinking used the whole reply budget (21 s) before answering. The thinking itself is never shown or spoken."),
    "work_context":     dict(attr="WORK_CONTEXT", type="int", min=4096, max=65536, step=4096, section="brain", label="Work mode context (tokens)"),
    "work_max_tokens":  dict(attr="WORK_MAX_TOKENS", type="int", min=512, max=16384, step=512, section="brain", label="Work mode reply length (tokens)"),
    "talk_rules":       dict(attr="TALK_RULES", type="bool", section="brain", label="Enforce how-to-talk rules",
                             help="No “man / dude / buddy”, no question tacked on the end, and the sentence cap below. Applies to local, vision and Claude answers."),
    "talk_max_sentences": dict(attr="TALK_MAX_SENTENCES", type="int", min=0, max=8, step=1, section="brain", label="Plain answers (sentences)",
                             help="Hard stop. “Tell me more”, “explain”, “walk me through”, “story” lift it for that answer. 0 = no cap."),
    "talk_banned_address": dict(attr="TALK_BANNED_ADDRESS", type="str", section="brain", label="Never call me",
                             help="Comma-separated. Removed only when ORA uses them to address you."),
    "memory_gated_topics": dict(attr="MEMORY_GATED_TOPICS", type="str", section="memory", label="Only when I bring it up",
                             help="Topics ORA never raises on its own (known: drinking). The lines stay in memory; recall brings them when you mention it."),
    "vision_enabled":   dict(attr="VISION_ENABLED", type="bool", section="brain", label="Vision (camera + screen)",
                             help="“What do you see” / “look at my screen” take one picture for that reply. The camera is on only while ORA looks; pictures are never saved."),
    "vision_camera_px": dict(attr="VISION_CAMERA_PX", type="int", min=384, max=1280, step=64, section="brain", label="Camera picture size (px)",
                             help="Longest side. 768 ≈ 600 prompt tokens."),
    "vision_screen_px": dict(attr="VISION_SCREEN_PX", type="int", min=768, max=2048, step=128, section="brain", label="Screen picture size (px)",
                             help="Longest side. Below 1536 the 9B can't read text on a wide monitor."),
    # ---- flow
    "first_chunk_chars": dict(attr="FIRST_CHUNK_MIN_CHARS", type="int", min=4, max=80, step=1, section="flow", label="First clause (min chars)"),
    "later_chunk_chars": dict(attr="LATER_CHUNK_MIN_CHARS", type="int", min=20, max=200, step=5, section="flow", label="Later clauses (min chars)"),
    "prebuffer_ms":     dict(attr="PLAYBACK_PREBUFFER_MS", type="int", min=0, max=1500, step=20, section="flow", label="Prebuffer (ms)"),
    "keepalive_db":     dict(attr="PLAYBACK_KEEPALIVE_DB", type="int", min=-96, max=-40, step=2, section="flow", label="Keep speakers awake (dB)",
                             help="An inaudible 40 Hz hum between replies so speakers, HDMI and Bluetooth never doze and swallow the first word. Raise toward -50 if the first word is still cut; -96 = off."),
    # ---- ears
    "vad_threshold":    dict(attr="VAD_THRESHOLD", type="float", min=0.2, max=0.9, step=0.01, section="ears", label="Speech sensitivity"),
    "silence_ms":       dict(attr="VAD_SILENCE_MS", type="int", min=150, max=1500, step=10, section="ears", label="End-of-turn silence (ms)"),
    "smart_turn":       dict(attr="SMART_TURN", type="choice", choices=["off", "shadow", "on"], section="ears", label="Smart end of turn",
                             help="on = Smart Turn listens to how you finish a sentence and answers sooner when you're done, waits when you're mid-thought (up to the max wait below). shadow = it only scores and logs (logs/metrics/turnend.jsonl). off = the silence above decides. While ORA is talking the silence above always decides."),
    "smart_turn_max_wait_ms": dict(attr="SMART_TURN_MAX_WAIT_MS", type="int", min=600, max=3000, step=100, section="ears", label="Smart Turn max wait (ms)",
                             help="When Smart Turn thinks you're mid-thought, this much silence ends your turn anyway."),
    "smart_turn_rescore_ms": dict(attr="SMART_TURN_RESCORE_MS", type="int", min=300, max=2000, step=50, section="ears", label="Smart Turn second look (ms)",
                             help="It listens once more at this much silence before the max wait."),
    "smart_turn_threshold": dict(attr="SMART_TURN_THRESHOLD", type="float", min=0.2, max=0.9, step=0.05, section="ears", label="Smart Turn confidence",
                             help="How sure it must be that you're done. Lower = answers sooner, more cut-offs."),
    "barge_in":         dict(attr="BARGE_IN", type="bool", section="ears", label="Interrupt by talking"),
    "barge_apology":    dict(attr="BARGE_APOLOGY", type="str", section="ears", label="Said when interrupted",
                             help="ORA stops, says this, and listens. Empty = stop silently."),
    "speaker_only_me":  dict(attr="SPEAKER_ONLY_ME", type="bool", section="ears", label="Only respond to me",
                             help="Needs a voiceprint (Learn my voice, below). Other voices, the TV and ORA's own echo are ignored."),
    "speaker_learn":    dict(attr="SPEAKER_LEARN", type="bool", section="ears", label="Keep learning my voice",
                             help="Lines of 2 s or more that clearly match your enrolled voice join this mic's print (up to 200, oldest out). Reset them in Voiceprint › Stats."),
    "speaker_threshold": dict(attr="SPEAKER_THRESHOLD", type="float", min=0.1, max=0.9, step=0.01, section="ears", label="Voice match bar (old print)",
                             help="Only used by the old 5-line voiceprint until you re-learn your voice. New prints set a bar per line length from your own lines — nudge those in Advanced."),
    "stt_device":       dict(attr="WHISPER_DEVICE", type="choice", choices=["auto", "cuda", "cpu"], effect=E_STT, section="ears", label="STT device"),
    "stt_compute":      dict(attr="WHISPER_COMPUTE_TYPE", type="choice", choices=["float16", "int8_float16", "int8", "auto"], effect=E_STT, section="ears", label="STT precision"),
    "stt_shadow_model": dict(attr="STT_SHADOW_MODEL", type="choice", choices=["off", "distil-small.en", "small.en", "distil-medium.en"],
                             section="ears", label="Compare with (test)",
                             help="Also transcribes every line with this model in the background and logs both, so the two can be compared. Never used for replies."),
    "whisper_model":    dict(attr="WHISPER_MODEL", type="choice", choices=["tiny.en", "base.en", "small.en", "medium.en"], effect=E_RESTART, section="ears", label="Whisper model"),
    # ---- session
    "wake_phrase":      dict(attr="WAKE_PHRASE", type="str", section="session", label="Wake phrase"),
    "wake_reply":       dict(attr="WAKE_REPLY", type="str", section="session", label="Wake reply"),
    "hibernate_minutes": dict(attr="HIBERNATE_MINUTES", type="int", min=0, max=240, step=1, section="session", label="Sleep after (min)", help="0 = never"),
    "greeting":         dict(attr="GREETING_TEXT", type="str", section="session", label="Greeting"),
    "greeting_pause_ms": dict(attr="GREETING_PAUSE_MS", type="int", min=0, max=3000, step=50, section="session", label="Pause before greeting (ms)", help="Quiet beat after Listen before ORA greets you."),
    "history_turns":    dict(attr="HISTORY_TURNS", type="int", min=1, max=40, step=1, section="session", label="Conversation memory (turns)", help="How many recent exchanges the model sees."),
    # ---- memory
    "memory_enabled":   dict(attr="MEMORY_ENABLED", type="bool", section="memory", label="Long-term memory"),
    "memory_seed_turns": dict(attr="MEMORY_SEED_TURNS", type="int", min=0, max=10, step=1, section="memory", label="Carry over from last session (turns)"),
    "recall_enabled":   dict(attr="RECALL_ENABLED", type="bool", section="memory", label="Recall past conversations",
                             help="Before each answer ORA searches everything it remembers and brings the best few dated pieces along. Off = only the profile core and the last few conversations."),
    "proactive_callbacks": dict(attr="PROACTIVE_CALLBACKS", type="bool", section="memory", label="Bring things up on its own",
                             help="ORA may mention an open thread from your last conversation when you start, or that you talked about something before (at most once every 5 turns)."),
    "memory_prompt_chars": dict(attr="MEMORY_MAX_PROMPT_CHARS", type="int", min=0, max=6000, step=100, section="memory", label="Profile extras in prompt (chars)",
                             help="Profile sections beyond the core (work, hobbies, tastes …). Used only while Recall is off or still loading — recall brings them when relevant."),
    "episodes_enabled": dict(attr="EPISODES_ENABLED", type="bool", section="memory", label="Summarise conversations",
                             help="While ORA is idle, the local brain writes a dated summary of each conversation. Stops the moment you talk."),
    "profile_learn":    dict(attr="PROFILE_LEARN", type="bool", section="memory", label="Learn from conversations",
                             help="Facts you state in conversation are added to memory/profile.md right away. Delete any line in the Memory tab."),
    # ---- images (A8)
    "image_enabled":    dict(attr="IMAGE_ENABLED", type="bool", section="images", label="Make images",
                             help="Say \u201cmake me an image of \u2026\u201d or \u201cchange the picture so \u2026\u201d. Off = those go to the chat model like anything else."),
    "image_aspect":     dict(attr="IMAGE_ASPECT", type="choice", choices=["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16"], section="images", label="Shape",
                             help="Auto picks from what you say (\u201cwide\u201d, \u201cphone wallpaper\u201d, \u201csquare\u201d); square otherwise."),
    "image_megapixels": dict(attr="IMAGE_MEGAPIXELS", type="float", min=0.5, max=2.0, step=0.1, section="images", label="Size (megapixels)",
                             help="1.0 \u2248 1248\u00d7832 at 3:2. Bigger is slower and needs more VRAM."),
    "image_steps":      dict(attr="IMAGE_STEPS", type="int", min=8, max=50, step=1, section="images", label="Steps",
                             help="25 = about 24 s on the 5080. Fewer is faster and rougher."),
    "image_rewrite":    dict(attr="IMAGE_REWRITE", type="bool", section="images", label="Expand my request",
                             help="The chat model turns a short request into a full scene description first (about a second)."),
    "image_free_vram":  dict(attr="IMAGE_FREE_VRAM", type="bool", section="images", label="Park the voice while painting",
                             help="Moves the voice to system memory so ComfyUI gets the GPU. ORA can\u2019t speak until the image is done."),
    "image_unload_llm": dict(attr="IMAGE_UNLOAD_LLM", type="bool", section="images", label="Also unload the chat model",
                             help="Frees ~6 GB more VRAM. Ollama reloads the 9B in ~10 s; LM Studio took 149 s in testing. Leave off unless images run out of memory."),
    "comfy_autostart":  dict(attr="COMFY_AUTOSTART", type="bool", section="images", label="Start ComfyUI when needed",
                             help="Launches ComfyUI in the background if it isn\u2019t already open. It keeps running after the image."),
    "comfy_url":        dict(attr="COMFY_URL", type="str", section="images", label="ComfyUI address"),
    # ---- advanced
    "llm_base_url":     dict(attr="LLM_BASE_URL", type="str", effect=E_LLM, section="advanced", label="LM Studio URL"),
    "ollama_url":       dict(attr="OLLAMA_URL", type="str", effect=E_LLM, section="advanced", label="Ollama URL",
                             help="Keep 127.0.0.1 — “localhost” costs about 2 s per new connection on Windows."),
    "ollama_ctx":       dict(attr="OLLAMA_CTX", type="int", min=2048, max=32768, step=1024, effect=E_BRAIN, section="advanced", label="Ollama context (tokens)",
                             help="Context the live model is loaded with. A change reloads it (a few seconds). ORA's prompts are about 2 k tokens plus history."),
    "ollama_autostart": dict(attr="OLLAMA_AUTOSTART", type="bool", section="advanced", label="Start Ollama if it isn't running",
                             help="At launch and whenever it stops answering. An Ollama already running (your launcher, the tray app) is left as it is; ORA never closes it."),
    "ollama_exe":       dict(attr="OLLAMA_EXE", type="str", section="advanced", label="Ollama program path",
                             help="Empty = find it (PATH, then %LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe)."),
    "llm_timeout_s":    dict(attr="LLM_TIMEOUT_S", type="int", min=10, max=300, step=5, effect=E_LLM, section="advanced", label="LLM timeout (s)"),
    "auto_open_browser": dict(attr="AUTO_OPEN_BROWSER", type="bool", section="advanced", label="Open browser on launch"),
    "log_level":        dict(attr="LOG_LEVEL", type="choice", choices=["INFO", "DEBUG", "WARNING"], effect=E_LOG, section="advanced", label="Log level"),
    "watchdog_auto":    dict(attr="WATCHDOG_AUTO_RECYCLE", type="bool", section="advanced", label="Auto-refresh voice engine on leaks",
                             help="The watchdog samples memory every minute. On a steady climb it refreshes the voice engine between turns (~30 s)."),
    "watchdog_voice_gb": dict(attr="WATCHDOG_WORKER_CEILING_GB", type="float", min=0.0, max=32.0, step=0.5, section="advanced",
                             label="Voice engine memory ceiling (GB)",
                             help="Above this the watchdog refreshes the voice engine. 0 = automatic: 1.5× what it uses right after loading (classic needs about 8.5 GB, Turbo about 3)."),
    "speaker_trust_s":  dict(attr="SPEAKER_TRUST_S", type="int", min=0, max=1800, step=10, section="advanced", label="Trust window (s)", help="After ORA recognises you, near-miss clips pass for this long. 0 = off."),
    "speaker_bar_nudge": dict(attr="SPEAKER_BAR_NUDGE", type="float", min=-0.15, max=0.15, step=0.01, section="advanced", label="Voice match: nudge the bars",
                             help="Moves every per-length bar of your voiceprint. + = stricter (fewer other voices get through), − = looser (you get ignored less)."),
    "speaker_learn_max": dict(attr="SPEAKER_LEARN_MAX", type="int", min=0, max=500, step=10, section="advanced", label="Voice match: learned clips kept",
                             help="Per mic. Oldest learned clip drops out past this. 0 = learn nothing."),
    "speaker_echo_margin": dict(attr="SPEAKER_ECHO_MARGIN", type="float", min=0.0, max=0.4, step=0.01, section="advanced", label="Voice match: extra bar while ORA talks",
                             help="ORA speaks in a clone of your voice, so talking over her must match you more closely."),
    "turn_watchdog_s":  dict(attr="TURN_WATCHDOG_S", type="int", min=15, max=300, step=5, section="advanced", label="Turn watchdog (s)"),
}

SECTIONS = [
    ("appearance", "Appearance"),
    ("audio", "Audio"),
    ("voice", "Voice"),
    ("brain", "Brain"),
    ("flow", "Flow"),
    ("ears", "Ears"),
    ("session", "Session"),
    ("memory", "Memory"),
    ("images", "Images"),
    ("advanced", "Advanced"),
]

PRESETS = {
    "snappy":     dict(first_chunk_chars=6, later_chunk_chars=50, prebuffer_ms=140, max_tokens=120, silence_ms=350),
    "natural":    dict(first_chunk_chars=8, later_chunk_chars=60, prebuffer_ms=200, max_tokens=160, silence_ms=400),
    "thoughtful": dict(first_chunk_chars=14, later_chunk_chars=90, prebuffer_ms=300, max_tokens=260, silence_ms=600),
}

# v1 settings.json keys that mean the same thing under a new name
_MIGRATE: dict[str, str] = {}
_DROPPED_PREFIXES = ("avatar_", "vision_")
# chunking/prebuffer keys had different semantics in v1 and were owned by the
# old autotune (it left "survival" values behind) — v2 starts from its defaults
_DROPPED = {"chunk_size", "sequential_tts", "first_chunk_chars", "later_chunk_chars", "prebuffer_ms"}


def defaults() -> dict:
    return {k: getattr(config, s["attr"]) for k, s in SCHEMA.items()}


def values() -> dict:
    return defaults()


def _relocate_voice(path: str) -> str:
    """A voice saved as an absolute path survives a project move: if the file is
    gone but the same file exists under this project's voices/, use that."""
    if not path:
        return path
    from pathlib import PureWindowsPath, Path
    if Path(path).exists():
        return path
    parts = PureWindowsPath(path).parts
    low = [x.lower() for x in parts]
    if "voices" in low:
        i = len(low) - 1 - low[::-1].index("voices")
        cand = config.ROOT.joinpath("voices", *parts[i + 1:])
        if cand.exists():
            log.info("voice moved with the project: %s -> %s", path, cand)
            return str(cand)
    return path


def _coerce(key: str, raw):
    s = SCHEMA[key]
    t = s["type"]
    if t == "bool":
        return bool(raw) if not isinstance(raw, str) else raw.lower() in ("1", "true", "on", "yes")
    if t == "int":
        v = int(round(float(raw)))
    elif t == "float":
        v = float(raw)
    elif t == "choice":
        v = str(raw)
        if v not in s["choices"]:
            raise ValueError(f"{key}: {v!r} not in {s['choices']}")
        return v
    elif t == "voice":
        return _relocate_voice("" if raw is None else str(raw))
    elif t == "device":
        return "" if raw is None else str(raw)[:512]
    else:
        return "" if raw is None else str(raw)
    if "min" in s:
        v = max(s["min"], v)
    if "max" in s:
        v = min(s["max"], v)
    return v


def apply(changes: dict, *, persist: bool = True) -> tuple[dict, set[str]]:
    """Write validated values into config. Returns (applied, effects)."""
    applied: dict = {}
    effects: set[str] = set()
    for key, raw in (changes or {}).items():
        if key not in SCHEMA:
            continue
        try:
            v = _coerce(key, raw)
        except Exception as exc:
            log.warning("setting %s rejected: %s", key, exc)
            continue
        s = SCHEMA[key]
        if getattr(config, s["attr"]) == v:
            continue
        setattr(config, s["attr"], v)
        applied[key] = v
        if s.get("effect"):
            effects.add(s["effect"])
    if applied and persist:
        save()
    return applied, effects


def apply_preset(name: str) -> tuple[dict, set[str]]:
    p = PRESETS.get(name)
    if not p:
        return {}, set()
    return apply(dict(p))


_EXTRA_KEY = "_advisor"
_extra: dict = {"auto_tune": True, "user_overrides": [], "user_presets": {}, "last_autotune": None}


def extra() -> dict:
    """Advisor state persisted beside the settings (overrides, presets, auto flag)."""
    return _extra


_APPEAR_KEY = "_appearance"
_appearance: dict = {}          # A5: the stage form + per-form colours/levels, owned by the browser (Tune › Appearance)


def appearance() -> dict:
    return _appearance


def save_appearance(state: dict) -> None:
    if not isinstance(state, dict):
        return
    raw = json.dumps(state)
    if len(raw) > 64_000:          # a colour/level blob is ~3 KB; refuse anything silly
        raise ValueError("appearance too large")
    _appearance.clear()
    _appearance.update(json.loads(raw))
    save()


def save_extra(state: dict) -> None:
    _extra.update(state)
    save()


def load() -> dict:
    """Overlay settings.json onto config at boot. Returns what was applied."""
    if not PATH.exists():
        return {}
    try:
        raw = json.loads(PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("settings.json unreadable (%s) — using defaults", exc)
        return {}
    if isinstance(raw.get(_EXTRA_KEY), dict):
        _extra.update(raw[_EXTRA_KEY])
    if isinstance(raw.get(_APPEAR_KEY), dict):
        _appearance.update(raw[_APPEAR_KEY])
    clean = {}
    for k, v in raw.items():
        if k in (_EXTRA_KEY, _APPEAR_KEY) or k == "_schema" or k.startswith(_DROPPED_PREFIXES):
            continue
        if k in _DROPPED and raw.get("_schema") != 2:     # only v1 files lose these
            continue
        clean[_MIGRATE.get(k, k)] = v
    applied, _ = apply(clean, persist=False)
    if set(k for k in raw if k not in (_EXTRA_KEY, _APPEAR_KEY)) != set(clean):
        save()      # rewrite without the dead keys
    return applied


_saved: dict = {}          # path → last text written by save()


def save() -> None:
    with _lock:
        try:
            tmp = PATH.with_suffix(".json.tmp")
            data = values()
            data["_schema"] = 2
            data[_EXTRA_KEY] = _extra
            if _appearance:
                data[_APPEAR_KEY] = _appearance
            text = json.dumps(data, indent=2, ensure_ascii=False)
            # O4 #22: save() runs on the event loop (apply, advisor state); most calls change
            # nothing on disk — skip those (no fsync here, so a real write stays ~1 ms)
            if text == _saved.get(str(PATH)) and PATH.exists():
                return
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(PATH)
            _saved[str(PATH)] = text
        except Exception:
            log.exception("could not save settings.json")


def schema_payload() -> dict:
    fields = []
    for key, s in SCHEMA.items():
        f = {"key": key, "label": s["label"], "type": s["type"], "section": s["section"]}
        for k in ("min", "max", "step", "choices", "help", "backend"):
            if k in s:
                f[k] = s[k]
        if s.get("effect") == E_RESTART:
            f["restart"] = True
        fields.append(f)
    return {"sections": SECTIONS, "fields": fields, "values": values(),
            "presets": list(PRESETS)}


VOICE_EXTS = (".wav", ".mp3", ".flac", ".ogg")      # A15.1: librosa/soundfile reads all four


def list_voices() -> list[dict]:
    """Every voice clip under voices/ (wav, mp3, flac, ogg), recursively, plus the built-in voice."""
    root = config.ROOT / "voices"
    out = [{"path": "", "name": "Built-in (Turbo default)"}]
    if not root.exists():
        return out
    clips = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VOICE_EXTS]
    for p in sorted(clips, key=lambda x: str(x).lower()):
        rel = p.relative_to(root)
        out.append({"path": str(p), "name": str(rel.with_suffix("")).replace("\\", "/")})
    return out
