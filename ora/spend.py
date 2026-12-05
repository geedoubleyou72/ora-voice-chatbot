"""
A7 budget ledger — what Claude costs, month to date, and the hard cap.

Every cloud call appends one row to logs/metrics/spend.jsonl (written
synchronously here, not through log.jsonl, so the ledger exists even with
metrics off). Before a call, `check()` prices the worst case (prompt estimate
+ max_tokens) and refuses if it would cross the monthly cap — the cap is never
exceeded by more than rounding. A6 agents share the same ledger and cap.

Month = calendar month in local time (Grant's month, not UTC's).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import config

log = logging.getLogger("ora.spend")

CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.10
CHARS_PER_TOKEN = 3.5            # conservative (over-estimates tokens) for the pre-call check


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    web_search_requests: int = 0  # A7.1: server-side searches (billed per search)
    estimated: bool = False      # True when the stream was cut before the API reported final usage

    def merge(self, d: dict) -> None:
        """Fold an API usage dict in (message_start, then message_delta)."""
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            v = d.get(k)
            if isinstance(v, (int, float)) and v > getattr(self, k):
                setattr(self, k, int(v))
        stu = d.get("server_tool_use") or {}
        v = stu.get("web_search_requests") if isinstance(stu, dict) else None
        if isinstance(v, (int, float)) and v > self.web_search_requests:
            self.web_search_requests = int(v)

    def add(self, o: "Usage") -> None:
        """Sum another request's usage in (pause_turn continuations are separate requests)."""
        self.input_tokens += o.input_tokens
        self.output_tokens += o.output_tokens
        self.cache_creation_input_tokens += o.cache_creation_input_tokens
        self.cache_read_input_tokens += o.cache_read_input_tokens
        self.web_search_requests += o.web_search_requests
        self.estimated = self.estimated or o.estimated

    def as_dict(self) -> dict:
        return {"in": self.input_tokens, "out": self.output_tokens,
                "cache_w": self.cache_creation_input_tokens, "cache_r": self.cache_read_input_tokens,
                **({"search": self.web_search_requests} if self.web_search_requests else {}),
                **({"est": True} if self.estimated else {})}


def prices() -> dict:
    t = getattr(config, "CLAUDE_PRICES", None)
    return t if isinstance(t, dict) and t else {"claude-opus-5-5": (4.0, 20.0)}


def price_of(model: str) -> tuple[float, float, bool]:
    """(input $/M, output $/M, known). Unknown model → dearest row, known=False."""
    t = prices()
    if model in t:
        i, o = t[model]
        return float(i), float(o), True
    # tolerate dated ids ("claude-x-2026…") by prefix
    for k, (i, o) in t.items():
        if model.startswith(k):
            return float(i), float(o), True
    i, o = max(((float(a), float(b)) for a, b in t.values()), key=lambda r: r[0] + r[1])
    return i, o, False


def tier_of(model: str, prompt_tokens: int) -> Optional[tuple[float, float]]:
    """Long-prompt price (input, output $/M) when the prompt crosses the model's tier line, else None."""
    t = getattr(config, "CLAUDE_PRICE_TIERS", None) or {}
    row = t.get(model) or next((v for k, v in t.items() if model.startswith(k)), None)
    if row and prompt_tokens > int(row[0]):
        return float(row[1]), float(row[2])
    return None


def cost(model: str, u: Usage) -> float:
    pi, po, _ = price_of(model)
    over = tier_of(model, u.input_tokens + u.cache_creation_input_tokens + u.cache_read_input_tokens)
    if over:
        pi, po = over
    usd = (u.input_tokens * pi
           + u.cache_creation_input_tokens * pi * CACHE_WRITE_MULT
           + u.cache_read_input_tokens * pi * CACHE_READ_MULT
           + u.output_tokens * po) / 1_000_000
    usd += u.web_search_requests * float(getattr(config, "A7_SEARCH_PRICE_USD", 0.01))
    return round(usd, 6)


def estimate_tokens(text_chars: int) -> int:
    return int(text_chars / CHARS_PER_TOKEN) + 8


def worst_case(model: str, prompt_chars: int, max_tokens: int, searches: int = 0) -> float:
    """Most a call can cost. Each possible search adds its fee + an estimate of the result tokens."""
    extra_in = searches * int(getattr(config, "A7_SEARCH_RESULT_TOKENS", 8000))
    return cost(model, Usage(input_tokens=estimate_tokens(prompt_chars) + extra_in, output_tokens=int(max_tokens),
                             web_search_requests=int(searches)))


def month_key(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m", time.localtime(ts if ts is not None else time.time()))


@dataclass
class Verdict:
    ok: bool
    month_to_date: float
    cap: float
    estimate: float
    reason: str = ""

    @property
    def remaining(self) -> float:
        return max(0.0, self.cap - self.month_to_date)


class Ledger:
    def __init__(self, path: Optional[Path] = None, *, cap: Optional[Callable[[], float]] = None,
                 clock: Callable[[], float] = time.time):
        if path is None:
            from . import log as _log
            path = _log.METRICS_DIR / "spend.jsonl"
        self.path = Path(path)
        self._cap = cap or (lambda: float(config.A7_MONTHLY_CAP_USD))
        self._clock = clock
        self._lock = threading.Lock()
        self._month = ""
        self._mtd = 0.0
        self._calls = 0
        self._loaded = False

    # ---- reading ----------------------------------------------------------
    def _load(self, month: str) -> None:
        total, calls, bad = 0.0, 0, 0
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        bad += 1
                        continue
                    if row.get("month") == month:
                        total += float(row.get("usd") or 0.0)
                        calls += 1
        except FileNotFoundError:
            pass
        if bad:
            log.warning("spend ledger: skipped %d unreadable line(s) in %s", bad, self.path.name)
        self._month, self._mtd, self._calls, self._loaded = month, total, calls, True

    def _sync(self) -> None:
        m = month_key(self._clock())
        if not self._loaded or m != self._month:
            self._load(m)

    def month_to_date(self) -> float:
        with self._lock:
            self._sync()
            return round(self._mtd, 6)

    def summary(self) -> dict:
        with self._lock:
            self._sync()
            cap = float(self._cap())
            return {"month": self._month, "usd": round(self._mtd, 4), "cap": cap,
                    "remaining": round(max(0.0, cap - self._mtd), 4), "calls": self._calls}

    # ---- the gate ---------------------------------------------------------
    def check(self, estimate: float = 0.0) -> Verdict:
        with self._lock:
            self._sync()
            cap = float(self._cap())
            mtd = self._mtd
        if cap <= 0:
            return Verdict(False, mtd, cap, estimate, "monthly cap is set to zero")
        if mtd >= cap:
            return Verdict(False, mtd, cap, estimate, f"monthly cap reached (${mtd:.2f} of ${cap:.2f})")
        if mtd + estimate > cap:
            return Verdict(False, mtd, cap, estimate,
                           f"this call could cost up to ${estimate:.3f} and only ${cap - mtd:.3f} is left this month")
        return Verdict(True, mtd, cap, estimate)

    # ---- writing ----------------------------------------------------------
    def record(self, *, model: str, usage: Usage, purpose: str, ms: int, ok: bool,
               note: str = "") -> float:
        usd = cost(model, usage)
        now = self._clock()
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)), "month": month_key(now),
               "purpose": purpose, "model": model, **usage.as_dict(), "usd": usd, "ms": int(ms), "ok": bool(ok)}
        if note:
            row["note"] = note[:200]
        if not price_of(model)[2]:
            row["price"] = "unknown-model"
        with self._lock:
            self._sync()
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                _fsync_later(self.path)       # O4 #22: the fsync (5–30 ms on Windows) off the event loop
            except Exception as e:
                log.error("spend ledger write failed (%s) — counted in memory only", e)
            if row["month"] == self._month:
                self._mtd += usd
                self._calls += 1
        return usd


class RunTally:
    """A6 per-run cap. The monthly gate stays in Ledger.check; this one stops a single run."""

    def __init__(self, budget: float):
        self.budget = max(0.0, float(budget))
        self.spent = 0.0
        self.calls = 0

    def add(self, usd: float) -> None:
        self.spent = round(self.spent + max(0.0, float(usd)), 6)
        self.calls += 1

    @property
    def remaining(self) -> float:
        return max(0.0, round(self.budget - self.spent, 6))

    def check(self, estimate: float) -> Verdict:
        if self.remaining <= 0:
            return Verdict(False, self.spent, self.budget, estimate,
                           f"this task's limit is used up (${self.spent:.3f} of ${self.budget:.2f})")
        if estimate > self.remaining:
            return Verdict(False, self.spent, self.budget, estimate,
                           f"the next step could cost up to ${estimate:.3f} and only ${self.remaining:.3f} "
                           f"of this task's ${self.budget:.2f} is left")
        return Verdict(True, self.spent, self.budget, estimate)


_default: Optional[Ledger] = None
_dlock = threading.Lock()
_fsync_pool = None


def _fsync_later(path) -> None:
    """The row is already written + flushed (visible to readers); this makes it durable."""
    global _fsync_pool
    def work():
        try:
            with open(path, "a", encoding="utf-8") as f:
                os.fsync(f.fileno())
        except Exception as e:
            log.debug("spend ledger fsync: %s", e)
    try:
        if _fsync_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            _fsync_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ora-spend-fsync")
        _fsync_pool.submit(work)
    except Exception:
        work()


def ledger() -> Ledger:
    global _default
    with _dlock:
        if _default is None:
            _default = Ledger()
        return _default
