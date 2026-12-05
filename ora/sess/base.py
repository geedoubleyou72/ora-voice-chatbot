"""Turn, ids and constants shared by Session and its mixins."""
from __future__ import annotations

import asyncio
import concurrent.futures
import re
import time
from typing import Optional

_turn_counter = 0

# said while ORA paints: stop the job (matched on the transcript, no LLM)
_CANCEL = re.compile(r"^\s*(?:(?:hey\s+)?ora[,.!]?\s+)?(?:ok(?:ay)?[,.]?\s+)?(?:please\s+)?"
                     r"(?:stop|cancel|abort|quit|never\s*mind|forget\s+(?:it|that))"
                     r"(?:\s+(?:it|that|this|now|painting|drawing|the\s+(?:image|picture|painting|drawing)|please))*\s*[.!]*\s*$", re.I)
QUEUE_MAX = 3

# A10.3: recall runs here, never on the STT thread or the shared default pool,
# so a timed-out search can't hold up anything else
_RECALL_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="ora-recall")


def next_turn_id() -> int:
    global _turn_counter
    _turn_counter += 1
    return _turn_counter


# what Whisper base.en "hears" in breath, clicks and room noise — never a reason to stop ORA
_WHISPER_NOISE = {"you", "thank you", "thanks", "thank you very much", "thanks for watching", "bye", "uh", "um", "hmm", "oh"}


class _Deflected(Exception):
    """The 8B opened with "I can't know that" — hand the turn to Claude instead (A7)."""
    def __init__(self, clause: str):
        super().__init__(clause)
        self.clause = clause


class Turn:
    def __init__(self, source: str, user_text: str = ""):
        self.id = next_turn_id()
        self.source = source            # voice | text | system
        self.greeting = False           # the opening line: barge-in proof
        self.user_text = user_text
        self.t0 = time.perf_counter()
        self.stt_ms: Optional[float] = None
        self.ttft_ms: Optional[float] = None
        self.first_clause_ms: Optional[float] = None
        self.clause0_chars = 0                 # A4 O2: length of the first spoken clause (its render is the wait)
        self.first_audio_ms: Optional[float] = None
        self.first_gen_ms: Optional[float] = None   # clause-0 render time (logged on the done line)
        self.total_ms: Optional[float] = None
        self.reply = ""
        self.clauses = 0
        self.pending: set[int] = set()
        self.llm_done = False
        self.cancelled = False
        self.audio_s = 0.0
        self.gen_ms = 0.0
        self.audio_started = False
        self.complete = asyncio.Event()
        self.task: Optional[asyncio.Task] = None
        self.claude: Optional[dict] = None   # A7: set when the turn went to Claude
        self.work = False                     # A11: answered by the work-mode model (text, no voice)
        self.recall_ms: Optional[float] = None  # A10.3: recall search time (None = not run)
        self.recall_hits = 0
        self.vision: Optional[dict] = None    # A12: {"src", "w", "h", "capture_ms", …} — never the picture
        self.answer_seq: Optional[int] = None   # A12: first clause of the answer (after "Let me look.")
        self.answer_audio_ms: Optional[float] = None

    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def maybe_complete(self) -> None:
        if self.llm_done and not self.pending:
            self.complete.set()
