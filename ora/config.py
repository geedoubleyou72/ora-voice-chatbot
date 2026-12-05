"""
Every tunable in one place.

Precedence (lowest → highest):
  1. the defaults below
  2. ORA_<NAME> environment variables (typed by the default's type)
  3. settings.json (the Tune panel's persisted choices — see settings.py)
  4. live changes from the Tune panel (settings.apply)

Modules read `config.X` at the moment they need it, so a live change takes
effect on the next frame / turn without a restart — except the handful of
keys settings.py marks restart-only.
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

VERSION = "2.0.0"

# --- server -----------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 8008
AUTO_OPEN_BROWSER = True
DEVICE = "auto"                 # auto | cuda | cpu — default for STT and TTS

# --- audio in ----------------------------------------------------------------
SAMPLE_RATE = 16000
VAD_FRAME = 512                 # Silero wants exactly 512 samples @ 16 kHz
VAD_THRESHOLD = 0.45
VAD_SILENCE_MS = 400            # trailing silence that ends a turn
VAD_MIN_SPEECH_MS = 200         # shorter bursts are ignored (clicks, breaths)
VAD_PREROLL_MS = 300            # audio kept from before speech onset
VAD_MAX_UTTERANCE_S = 30
VAD_STOP_MS = 200               # A17: silence at which Smart Turn is asked "is he done?"
SMART_TURN = "on"               # A17: off | shadow (score + log; the silence rule decides) | on (N2: Smart Turn decides while ORA is quiet)
SMART_TURN_THRESHOLD = 0.5      # A17: p_complete at/above this = "done"
SMART_TURN_MAX_WAIT_MS = 1200   # A17 N2: longest wait when Smart Turn says "not done" (Grant 2026-11-14: 1200, was 2000)
SMART_TURN_RESCORE_MS = 600    # A17 N2: one more score at this much silence when the first said "not done" (was 800)
SMART_TURN_RESUME_MS = 2000     # A17 shadow: he talks again this soon after an end → logged as a mid-thought cut
SMART_TURN_THREADS = 1          # A17: onnxruntime CPU threads
BARGE_IN = True
BARGE_IN_FRAMES = 6             # consecutive speech frames to count as barge-in (6 × 32 ms)
BARGE_APOLOGY = "Sorry."        # said (pre-rendered, instant) when you talk over ORA; "" = stop silently
BARGE_CHECK_S = 0.45            # how much of your interruption ORA hears before deciding (then ~40 ms Whisper)
BARGE_ECHO_OVERLAP = 0.6        # transcript words found in what ORA is saying ≥ this share → her own echo, keep talking

# --- speech to text ----------------------------------------------------------
WHISPER_MODEL = "base.en"
WHISPER_DEVICE = "auto"
WHISPER_COMPUTE_TYPE = "float16"   # float16 | int8_float16 | int8 | auto
WHISPER_LANGUAGE = "en"
WHISPER_BEAM_SIZE = 1

# --- language model ----------------------------------------------------------
LLM_BASE_URL = "http://localhost:1234/v1"
LLM_API_KEY = "lm-studio"
LLM_MODEL = ""                  # empty → LM Studio's loaded model that fits (llm.pick), else a downloaded one
LLM_PREFER = ("qwen3.5-9b", "llama-3.1-8b")   # O6: approved live brains (A11), tried in order when picking
LLM_MAX_TOKENS = 160
LLM_TEMPERATURE = 0.35
LLM_TIMEOUT_S = 60
LLM_TTL_S = 86400               # A4 O2: idle TTL sent with every LM Studio request (JIT loads default to 60 min,
                                # then the next turn pays a reload — 2026-10-08 17:55: ttft 2062 ms, VRAM 14.2 GB free)
LLM_KEEPWARM_MIN = 20           # ping LM Studio with a 1-token request after this many idle minutes (0 = off)
HISTORY_TURNS = 12
SYSTEM_PROMPT = (
    "You are ORA, a voice assistant. Your replies are spoken aloud, so keep "
    "them short and conversational, one or two sentences. Never use "
    "markdown, bullet points, emoji, code blocks, or stage directions in "
    "brackets or braces. Write numbers, dates and symbols out as words the way "
    "a person would say them. If a full answer would be long, give the short "
    "version first and offer to go deeper."
)

# --- clause pipeline ---------------------------------------------------------
FIRST_CHUNK_MIN_CHARS = 8       # first clause may be cut at punctuation after this
FIRST_CHUNK_MAX_CHARS = 40      # ... or at a space once this long (clause-0 render ≈ 178 ms + 219 ms per audio second, A4 O2)
LATER_CHUNK_MIN_CHARS = 60      # later clauses only at sentence end after this
MAX_CHUNK_CHARS = 200           # hard cut at a space
TTS_MIN_CHARS = 2

# --- text to speech ----------------------------------------------------------
TTS_ENGINE = "turbo"            # turbo | classic
TTS_DEVICE = "auto"
TTS_VOICE_WAV = ""              # reference clip; empty = model's built-in voice
TTS_EXAGGERATION = 0.5          # classic only (Turbo ignores)
TTS_CFG_WEIGHT = 0.3            # classic only (Turbo ignores)
TTS_TEMPERATURE = 0.8
TTS_EDGE_FADE_MS = 6            # fade at clause boundaries to kill clicks
TTS_WARMUP = True
TTS_FIRST_LEAD_MS = 120         # silence kept before a reply's first clause (soft first words were clipped)
TTS_LEAD_SIL_TOKENS = 3         # Turbo: silence tokens put BEFORE the speech (40 ms each). Turbo only pads the end, then
                                # zeroes + fades its first 40 ms (trim_fade) — that erased first-word onsets ("Painting" → "Heating", 2026-10-07)
TTS_DROP_LAST_TOKEN = True      # A15: trim the end-of-clause noise token (classic: last 40 ms cut; Turbo: token dropped before its silence)
TTS_T3_FAST = True              # A4 O2: Turbo token loop with one GPU sync per 8 tokens instead of 2 per token (same tokens; verified at boot)
TTS_T3_BF16 = False             # A4 O2: bf16 on Turbo's T3 — faster, may change the voice slightly (A/B only)
TTS_DEBUG_CLAUSE0 = 0           # save the raw first clause of this many replies per run to logs/debug/clause0 + hear it back (0 = off;
                                # first-word clipping was solved 2026-10-07 — set 10 to diagnose it again)

# --- playback (client) -------------------------------------------------------
PLAYBACK_PREBUFFER_MS = 200
PLAYBACK_KEEPALIVE_DB = -60      # inaudible 40 Hz hum between replies so the output device never sleeps (was ±1 LSB ≈ -90 dB,
                                 # which Windows can round to digital silence → device dozes → first word lost on wake). -96 = off

# --- speaker verification (A3) -----------------------------------------------
SPEAKER_ONLY_ME = True            # gate is live only once a voiceprint exists
SPEAKER_THRESHOLD = 0.40          # cosine bar; enrollment suggests one for this voice
SPEAKER_SHORT_S = 1.0             # clips shorter than this ("yes") ...
SPEAKER_SHORT_RELIEF = 0.08       # ... get this much off the bar
SPEAKER_ECHO_MARGIN = 0.15        # added while ORA is talking (her voice is cloned from yours)
SPEAKER_TRUST_S = 180             # after a verified match, short "grey zone" clips pass for this long (0 = off)
SPEAKER_TRUST_RELIEF = 0.15       # how far under the bar a grey-zone clip may score (ORA silent only)
SPEAKER_DEVICE = "auto"
SPEAKER_TOPK = 3                 # A13: a line scores the mean of its 3 closest voiceprint clips
SPEAKER_BAR_NUDGE = 0.0          # A13: added to every per-length bar of a v2 print (Tune › Advanced)
SPEAKER_LEARN = True             # A13 S2: lines that clearly match the ENROLLED clips (≥ 2 s, ORA silent) join this mic's print
SPEAKER_LEARN_MAX = 200          # A13 S2: rolling cap on learned clips per mic (oldest out)
SPEAKER_IGNORED_KEEP = 5         # A13 S2: ignored lines kept (RAM only) for ▶ play / "That was me"
SPEAKER_IGNORED_TTL = 120        # ... for this many seconds
SPEAKER_THAT_WAS_ME_S = 30       # A13 S2: saying "that was me" this soon after an ignored line runs it
SPEAKER_SHADOW = True            # A13 S0: score + log every line while a voiceprint exists, even with Only me off (never blocks)

# --- resource watchdog (A2) ---------------------------------------------------
WATCHDOG_ENABLED = True
WATCHDOG_AUTO_RECYCLE = True      # refresh the voice engine between turns when it leaks
WATCHDOG_INTERVAL_S = 60          # one sample a minute
WATCHDOG_TREND_SAMPLES = 10       # leak = steady climb across this many samples (10 min)
WATCHDOG_IDLE_S = 60              # recycle only after this long with nothing said
WATCHDOG_MIN_RECYCLE_GAP_S = 900  # at most one auto-refresh per 15 min
WATCHDOG_MAX_RECYCLES_PER_HOUR = 3
WATCHDOG_WORKER_RSS_GB = 6.0      # voice engine RAM ceiling — the floor of the automatic ceiling
WATCHDOG_WORKER_VRAM_GB = 6.0     # voice engine VRAM ceiling (Turbo idles ~3 GB) — same
WATCHDOG_WORKER_CEILING_GB = 0.0  # A10.5: 0 = automatic (1.5x what the voice engine uses right after it
                                  # loads, never under the two above); classic idles ~8.4 GB, Turbo ~3
WATCHDOG_AUTO_HEADROOM = 1.5
WATCHDOG_GPU_FREE_MIN_GB = 0.8

# --- session -----------------------------------------------------------------
GREETING_TEXT = "ORA, at your command."
GREETING_PAUSE_MS = 600        # quiet beat between Listen and the greeting (also wakes the output device)
WAKE_PHRASE = "hey girl"
WAKE_REPLY = "Yo."
HIBERNATE_MINUTES = 20
TURN_WATCHDOG_S = 90

# --- work mode (A11) ---------------------------------------------------------
# "work mode": the voice parks, LM Studio swaps to a big model, replies are text on screen.
WORK_MODEL = "35b-a3b"          # matched (case-insensitive substring) against LM Studio's downloaded model keys
WORK_CONTEXT = 16384            # context length the work model is loaded with
WORK_MAX_TOKENS = 4096
WORK_TEMPERATURE = 0.6
WORK_HISTORY_TURNS = 20         # exchanges kept in work mode's own history
WORK_TURN_WATCHDOG_S = 600      # long code answers: 4096 tokens at ~15 tok/s ≈ 4.5 min
WORK_LOAD_TIMEOUT_S = 90        # A15.1: was 300 — every failed load on wut-da-shop sat 5 min in silence
WORK_RELOAD_RETRY_S = 5.0        # live brain back after work mode: 3 tries this far apart, checked against LM Studio
WORK_RELOAD_TIMEOUT_S = 60      # A15.1: one live-brain reload try (was 180)
WORK_BUSY_LINE = "Still switching models, one moment."          # spoken (pre-rendered only) to a line heard mid-switch
WORK_BUSY_LINE_GAP_S = 10.0
WORK_GIVE_UP_LINE = "The work model is taking too long, so I'm going back to voice mode."
WORK_LOAD_FAIL_LINE = "The work model didn't load, so I'm going back to voice mode."
WORK_SYSTEM_PROMPT = (
    "You are ORA in work mode, helping Grant with coding, technical questions and designing agents. "
    "Your replies are read on screen, not spoken: use Markdown, and put all code in fenced code blocks "
    "with the language named. Be direct and complete; no filler."
)

# --- memory ------------------------------------------------------------------
MEMORY_ENABLED = True
MEMORY_DIR = ""                 # empty → <root>/memory
MEMORY_MAX_PROMPT_CHARS = 1500  # non-core profile sections in the prompt — used only while recall can't cover them (A10.3)
MEMORY_SEED_TURNS = 3
# A10.2 profile + episodes
PROFILE_CORE_CHARS = 4800        # Basics · How to talk to me · Interaction patterns · People (~1,200 tokens)
PROFILE_LEARN = True             # episode builder adds lines it learned (each cites the exchange it came from)
PATTERNS_MIN_TURNS = 30          # L5 interaction stats need at least this many exchanges
EPISODES_ENABLED = True
EPISODES_IN_PROMPT = 3           # recent finished sessions summarised in the system prompt
EPISODE_MIN_TURNS = 3            # shorter sessions get a plain episode, no LLM
EPISODE_IDLE_S = 20              # build only after this long without speech or a turn
EPISODE_LIVE_IDLE_S = 900        # the live session gets its episode after 15 quiet minutes
EPISODE_INPUT_CHARS = 7000       # transcript budget per build
EPISODE_MAX_TOKENS = 2000       # O4 #4: 900 cut real replies off mid-JSON ("unparsable reply")
EPISODE_LEARNED_MAX = 8         # learned lines asked for per episode (an unbounded list ran out of tokens)
EPISODE_JSON_SCHEMA = True      # ask LM Studio for schema-constrained JSON; falls back to plain on a 400
EPISODE_TIMEOUT_S = 120
# A10 archive: every exchange in memory/ora.db (SQLite + full-text + vectors)
ARCHIVE_ENABLED = True
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # 384-d, via the installed torch + transformers
EMBED_DEVICE = "auto"          # auto → cuda when available, else cpu
EMBED_BATCH = 32
# A10.3 per-turn recall (ora/recall.py): dated snippets prepended to Grant's latest message only
RECALL_ENABLED = True            # Tune › Memory › Recall past conversations
RECALL_TIMEOUT_MS = 40           # hard cap — slower than this and the turn goes on without recall
RECALL_MIN_WORDS = 4             # shorter lines (and fillers) skip recall — memory/date questions never do
RECALL_MAX_HITS = 3              # conversation snippets per turn (exchanges + episodes)
RECALL_PROFILE_HITS = 2          # + non-core profile lines per turn
RECALL_MAX_CHARS = 1200          # ≈ 300 tokens for the whole block
RECALL_POOL = 20                 # candidates per list before fusion
RECALL_MIN_COS = 0.72            # floor: meaning match on its own (tune with tools/recall_check.py)
RECALL_KEYWORD_COS = 0.62        # floor: a top-5 keyword hit needs at least this much meaning too
RECALL_PROFILE_MIN_COS = 0.70    # floor for profile lines
RECALL_RECENCY_BOOST = 0.25      # newer memories win ties (decays over ~30 days)
PROACTIVE_CALLBACKS = True       # Tune › Memory: brings up an earlier talk on its own (greeting + mid-chat)
RECALL_CALLBACK_COS = 0.80       # mid-chat callback only on a strong match …
RECALL_CALLBACK_EVERY = 5        # … at most once every 5 turns, once per earlier conversation per session
GREETING_THREAD_DAYS = 7         # greeting mentions an open thread only from a conversation this recent
# A10.2b first-run interview (memory/interview_bank.json)
INTERVIEW_ENABLED = True         # starts on the first launch after A10, resumes until finished
INTERVIEW_FOLLOWUPS = True       # local model may ask one follow-up per answer (questions marked "f")
INTERVIEW_FOLLOWUP_TIMEOUT_S = 6.0   # no follow-up if the model is slower than this (scripted question instead)
INTERVIEW_FOLLOWUP_TOKENS = 120
INTERVIEW_DISTILL_TIMEOUT_S = 90
INTERVIEW_DISTILL_TOKENS = 700
INTERVIEW_LINES_PER_SECTION = 16

# --- logging -----------------------------------------------------------------
LOG_LEVEL = "INFO"
LOG_KEEP_RUNS = 20
LOG_METRICS = True

# --- Ollama brain (A18) — Tune › Brain › Backend switches live (R1) -----------------
LLM_BACKEND = "ollama"           # ollama | lmstudio — which server runs the live brain
BRAIN_DOWN_LINE = "My brain isn't running."     # pre-rendered; said at once when the brain's server doesn't answer
OLLAMA_URL = "http://127.0.0.1:11434"   # R0: "localhost" tries IPv6 first on Windows — ~2 s per new connection
OLLAMA_MODEL = ""                # empty → OLLAMA_PREFER, then the first downloaded model that fits
OLLAMA_PREFER = ("qwen3.5:9b",)  # matched as a substring of Ollama's model names, in order
OLLAMA_WORK_MODEL = "qwen3.6:35b"
OLLAMA_CTX = 8192                # num_ctx sent with every live-brain request
OLLAMA_AUTOSTART = True          # start `ollama serve` when nothing answers on OLLAMA_URL
OLLAMA_EXE = ""                  # empty → PATH, then %LOCALAPPDATA%\Programs\Ollama\ollama.exe
OLLAMA_START_TIMEOUT_S = 20.0
WORK_THINK = False               # R0: think on hit the 2000-token cap after 21 s with no answer; off = 0.7 s, 97 tok/s, right code

# --- ui (persisted for the browser) ------------------------------------------
UI_THEME = "ember"              # ember | tide | volt | kammer
UI_TEXT_SIZE = 15
UI_REDUCED_MOTION = False

# --- audio devices (A9: chosen in the browser, persisted here; "" = Windows default)
AUDIO_INPUT_ID = ""             # browser deviceId of the mic
AUDIO_INPUT_LABEL = ""          # its label, to re-match when Windows re-numbers ids
AUDIO_OUTPUT_ID = ""            # browser deviceId of the speakers
AUDIO_OUTPUT_LABEL = ""
CAMERA_ID = ""                  # A12: browser deviceId of the webcam ("" = Windows default)
CAMERA_LABEL = ""

# --- vision (A12: webcam + screen stills through the live brain) -------------
# --- talk rules (A14: Grant's "How to talk to me", enforced on what ORA says) ---
TALK_RULES = True                # address words out, closing question dropped, sentence cap on plain chat
TALK_MAX_SENTENCES = 2           # plain local replies; lifted by "tell me more", "explain", "story", … (0 = no cap)
TALK_PLAIN = True               # A16 C4: plain standard English — no dialect/slang/put-downs unless he asks
CLOCK_NOTE = True               # A16 C1: date/time + day counts for dated memory lines ride on each local message
CLOCK_DATES_MAX = 6
CORRECTIONS_FIX_MEMORY = True   # A16 C2: "No, …" after a reply → the profile line it contradicts is replaced
CORRECTION_TIMEOUT_S = 25
TALK_BANNED_ADDRESS = "man, dude, buddy, bro, pal"   # removed only when ORA addresses him with them
MEMORY_GATED_TOPICS = "drinking" # ORA brings these up only when he does (lines stay in memory; recall brings them when he raises it)
STT_SHADOW_MODEL = "off"        # A15 M3: also transcribe each line with this model in the background and log both ("off" = off)
ECHO_RECHECK_S = 2.0
BARGE_APOLOGY_MIN_GAP_S = 20.0   # "Sorry." at most this often (2026-10-12: six in ten seconds)
JOIN_UNANSWERED_S = 15.0         # his next line joins an unanswered one (ORA hadn't spoken yet) within this long             # a line this short heard while ORA talks is checked against her words (V2: her "Let me look." cut her off)
VISION_ENABLED = True            # "what do you see" / "look at my screen" → one picture on that turn
VISION_CAMERA_PX = 768           # longest side of a webcam frame (V0: 768² photo = 616 prompt tokens)
VISION_SCREEN_PX = 1536          # longest side of a screen grab (V0: 768 made screen text unreadable)
VISION_CAPTURE_TIMEOUT_S = 4.0   # camera open → frame back, else "I couldn't reach the camera."
VISION_SETTLE_MS = 400           # auto-exposure settle before the frame (~450 ms measured; V2 run 2 at 700 → ~750 ms, luma 60–91 — Grant: shorten)
VISION_LOOK_LINE = "Let me look."   # pre-rendered filler while the picture is taken
VISION_CLAUDE_ASK_S = 20.0       # "Send this picture to Claude?" — no answer in this long → answered locally
VISION_MAX_SENTENCES = 2         # spoken answer stops after this many sentences, whatever the model writes (Grant 2026-10-12)
VISION_MAX_TOKENS = 110          # spoken answer about a picture (1–2 short sentences; V2: 200 gave 14–23 s answers)
VISION_PREWARM = True            # one tiny picture after "ready" (V0: first picture cold = 8.7 s)
VISION_MAX_FRAME_BYTES = 3_000_000   # a frame from the browser bigger than this is refused

# --- images (A8: ComfyUI + Qwen Image 2.1) -----------------------------------
IMAGE_ENABLED = True             # "make me an image of …" paints; off = the request goes to the LLM like any other
COMFY_URL = "http://127.0.0.1:8188"
COMFY_ROOT = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Comfy-Desktop")   # ComfyUI Desktop data
COMFY_INSTANCE = "ComfyUI (1)"   # folder under ComfyUI-Installs that ORA launches headless
COMFY_AUTOSTART = True           # launch ComfyUI when it isn't already up on COMFY_URL
COMFY_START_TIMEOUT_S = 180
IMAGE_STEPS = 25
IMAGE_MEGAPIXELS = 1.0
IMAGE_ASPECT = "auto"            # auto = from the request, else e.g. "3:2"
IMAGE_EDIT_RESOLUTION = 1024     # reference image is resized to about this squared
IMAGE_FREE_VRAM = True           # park the voice on the CPU while painting
IMAGE_UNLOAD_LLM = False         # A8.1: the 8B stays loaded (bench: 27 s total vs 176 s with unload + 149 s reload)
IMAGE_REWRITE = True             # 8B expands the spoken request into a full description
IMAGE_REWRITE_WORDS = 180
IMAGE_TIMEOUT_S = 600
IMAGE_SUBFOLDER = "ORA"          # inside ComfyUI's output folder
IMAGE_VRAM_RESTORE_GB = 10.0     # after painting, wait (≤ IMAGE_FREE_WAIT_S) until ComfyUI has really let go of this much VRAM
IMAGE_FREE_WAIT_S = 30
IMAGE_FOLLOWUP_S = 600          # a bare "make it bluer" counts as an edit this long after the last image
IMAGE_DROP_MAX_MB = 25          # largest image accepted by drag-and-drop / paste

# --- Claude escalation (A7) — key lives in Windows Credential Manager, never here ---
A7_ENABLED = True                # the 8B may hand hard questions to Claude; "Think hard …" always does
A7_MODEL = "claude-opus-5-5"
A7_API_URL = "https://api.anthropic.com"
A7_API_VERSION = "2023-06-01"
A7_CONTEXT_TURNS = 6             # last N exchanges sent with the question (memory files never leave the PC)
A7_MAX_TOKENS = 4096             # request ceiling = Claude's thinking + the spoken answer (Opus 5.5 always thinks;
                                 # 400 let thinking eat the whole budget → stop max_tokens, no answer, 2026-10-08)
A7_SPOKEN_MAX_CHARS = 600        # safety net: stop speaking Claude's answer at the first sentence end past this (0 = off)
A7_EFFORT = "low"                # output_config.effort: low | medium | high — how hard Opus 5.5 thinks (speed + cost)
A7_TIMEOUT_S = 30.0              # longest silence between stream chunks before giving up
A7_CONNECT_TIMEOUT_S = 5.0
A7_USE_TOOL = True               # offer the 8B the ask_claude tool (native tool call on the stream)
A7_TAG_HINT = False              # also tell the 8B about the [ASK_CLAUDE] tag (fallback if its tool calls misfire)
A7_TOOL_HINT = True              # repeat "use ask_claude for current events / hard questions" in the 8B's system prompt
A7_LIVE_ROUTER = True            # news / scores / prices / weather / "latest" questions go straight to Claude (needs web search on)
A7_DEFLECT_RESCUE = True         # if the 8B's first clause is "I can't access current info…", hand off instead of saying it
A7_MONTHLY_CAP_USD = 15.0
# A7.1 — Claude may search the web on a hand-off (Anthropic's server-side tool; Claude decides when)
A7_WEB_SEARCH = True
A7_SEARCH_MAX_USES = 2           # searches per question
A7_SEARCH_TOOL = "web_search_20250305"
A7_SEARCH_PRICE_USD = 0.01       # $10 per 1,000 searches, plus the results as input tokens
A7_SEARCH_RESULT_TOKENS = 8000   # pre-call worst-case estimate of result tokens per search
A7_LOC_CITY = "Exampletown"
A7_LOC_REGION = "Texas"
A7_LOC_COUNTRY = "US"
A7_LOC_TZ = "America/Chicago"        # hard stop, shared with A6 agents (calendar month, local time)
# USD per million tokens: (input, output). Cache writes bill 1.25× input, cache reads 0.1× input.
# A model missing from this table is costed at the dearest row (never under-counted).
CLAUDE_PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),     # A6 agent runs
    "claude-haiku-5-5": (0.10, 0.50),     # A6 workflow composing + light jobs (≤ 100k-token prompts)
}
# Long-prompt tiers: model → (prompt tokens above which, input $/M, output $/M). Prompt = input + cache tokens.
CLAUDE_PRICE_TIERS = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
}

# --- Agents (A6) — cloud Claude runs tools; every action asks first ----------------
AGENT_ENABLED = True
AGENT_MODEL = "claude-sonnet-5-5"          # agent runs (G0 Q2)
AGENT_COMPOSE_MODEL = "claude-haiku-5-5"   # voice → workflow drafts, light jobs
AGENT_MAX_STEPS = 12                       # model calls per run, then it stops and says so
AGENT_MAX_TOKENS = 4096                    # per model call (thinking + text + tool calls)
AGENT_RUN_BUDGET_USD = 0.50                # per-run cap (a workflow may set its own); the monthly cap is shared with A7
AGENT_CONFIRM_TIMEOUT_S = 120.0            # an unanswered confirm card counts as "no" — nothing runs
AGENT_TOOL_TIMEOUT_S = 60.0                # one tool handler, then it's reported as failed
AGENT_RESULT_MAX_CHARS = 12000             # tool output sent back to Claude is clipped to this
AGENT_MAX_CONCURRENT = 2                   # runs at once; more are refused with a spoken reason
AGENT_EFFORT = ""                          # output_config.effort for agent calls ("" = model default)
AGENT_CACHE = True                         # cache_control on system + tools + conversation prefix

# --- health ------------------------------------------------------------------
HEALTH_INTERVAL_S = 5.0
LLM_PROBE_INTERVAL_S = 10.0


# ============================================================================
def _coerce(default, raw: str):
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(float(raw))
    if isinstance(default, float):
        return float(raw)
    return raw


def apply_env() -> list[str]:
    """Overlay ORA_* environment variables. Returns the names that changed."""
    changed = []
    g = globals()
    for name, default in list(g.items()):
        if not name.isupper() or name in ("HERE", "ROOT", "VERSION"):
            continue
        raw = os.environ.get("ORA_" + name)
        if raw is None:
            continue
        try:
            g[name] = _coerce(default, raw)
            changed.append(name)
        except Exception:
            pass
    return changed


def snapshot() -> dict:
    return {k: v for k, v in globals().items()
            if k.isupper() and k not in ("HERE", "ROOT")}


apply_env()
_boot_defaults = snapshot()        # code defaults + ORA_* env, before settings.json (lowercase: not in snapshot())


def changed_from_defaults() -> dict:
    """Values that differ from the code defaults — settings.json, Tune, the Advisor."""
    return {k: v for k, v in snapshot().items() if k not in _boot_defaults or _boot_defaults[k] != v}
