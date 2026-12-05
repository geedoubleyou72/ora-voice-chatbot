"""
Logging that never blocks the voice loop.

- One QueueHandler on the root logger; a QueueListener thread does the actual
  console + file writes. Nothing on the event loop or the VAD/STT threads
  ever touches disk for a log record.
- Console at INFO, file at INFO. DEBUG is opt-in (ORA_LOG_LEVEL=DEBUG) and
  even then the known chatterboxes (numba, httpx, huggingface, torch dynamo)
  are held at WARNING — that DEBUG spam was 98% of a 2.2 MB v1 log.
- One rotating logs/app.log (5 MB x 5); every line carries the run stamp.
- logs/install: environment-<stamp>.txt pruned to LOG_KEEP_RUNS, pip-*.log to the newest 3.
- jsonl(): metrics rows appended by the same background thread.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import time
from pathlib import Path

from . import config

RUN_STAMP = time.strftime("%Y%m%d-%H%M%S")
LOG_DIR = config.ROOT / "logs"
METRICS_DIR = LOG_DIR / "metrics"
INSTALL_DIR = LOG_DIR / "install"

class _NoiseFilter(logging.Filter):
    """O6: drop sub-WARNING records from _NOISY loggers whatever level they set."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno >= logging.WARNING:
            return True
        n = record.name
        return not any(n == p or n.startswith(p + ".") for p in _NOISY)


_NOISY = (
    "numba", "httpx", "httpcore", "urllib3", "filelock", "huggingface_hub",
    "torch", "torch._dynamo", "torch._inductor", "transformers", "diffusers",
    "matplotlib", "PIL", "asyncio", "websockets", "uvicorn.access", "hpack",
    "h5py", "fsspec", "s3tokenizer", "faster_whisper", "speechbrain",
)

_listener: logging.handlers.QueueListener | None = None
_jsonl_q: "queue.Queue[tuple[Path, dict]]" = queue.Queue()
_jsonl_thread: threading.Thread | None = None
run_log_path: Path | None = None


class _Fmt(logging.Formatter):
    """TIMESTAMP | LEVEL | module.function:LINE | session_id | message"""

    def format(self, record: logging.LogRecord) -> str:
        record.session = RUN_STAMP
        return super().format(record)

    def formatTime(self, record, datefmt=None):
        t = time.localtime(record.created)
        return time.strftime("%Y-%m-%d %H:%M:%S", t) + f".{int(record.msecs):03d}"


def setup(level: str | None = None, *, name: str = "server") -> Path:
    """Install the queue-based handlers. Safe to call once per process."""
    global _listener, run_log_path, _jsonl_thread
    for d in (METRICS_DIR, INSTALL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    lvl = getattr(logging, (level or config.LOG_LEVEL or "INFO").upper(), logging.INFO)
    fmt = _Fmt("%(asctime)s | %(levelname)-7s | %(name)s.%(funcName)s:%(lineno)d | %(session)s | %(message)s")
    console_fmt = _Fmt("%(asctime)s %(levelname)-5s %(name)s: %(message)s")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(lvl)
    console.setFormatter(console_fmt)

    # rotating app.log (5 MB x 5) is the record; every line carries the session id
    run_log_path = LOG_DIR / "app.log"
    fh = logging.handlers.RotatingFileHandler(run_log_path, maxBytes=5 * 1024 * 1024,
                                              backupCount=5, encoding="utf-8")
    fh.setLevel(lvl)
    fh.setFormatter(fmt)

    q: "queue.Queue[logging.LogRecord]" = queue.Queue(-1)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(logging.handlers.QueueHandler(q))
    root.setLevel(lvl)
    for n in _NOISY:
        logging.getLogger(n).setLevel(logging.WARNING)
    # O6: libraries that reset their own logger levels on import (speechbrain's
    # dictConfig put "Fetch …" lines back at INFO) are held at the handler instead
    for h in root.handlers:
        h.addFilter(_NoiseFilter())

    _listener = logging.handlers.QueueListener(q, console, fh, respect_handler_level=True)
    _listener.start()

    _jsonl_thread = threading.Thread(target=_jsonl_writer, name="ora-jsonl", daemon=True)
    _jsonl_thread.start()

    return run_log_path


def set_level(level: str) -> None:
    lvl = getattr(logging, (level or "INFO").upper(), logging.INFO)
    logging.getLogger().setLevel(lvl)
    if _listener:
        for h in _listener.handlers:
            h.setLevel(lvl)


def tail(n: int = 200) -> list[str]:
    """Last n lines of app.log (for Copy Diagnostics)."""
    try:
        with open(LOG_DIR / "app.log", "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            data = fh.read().decode("utf-8", "replace")
        return data.splitlines()[-n:]
    except Exception:
        return []


def shutdown() -> None:
    global _listener
    _jsonl_q.put((Path(""), {}))   # sentinel
    if _jsonl_thread:
        _jsonl_thread.join(timeout=2)
    if _listener:
        try:
            _listener.stop()
        except Exception:
            pass
        _listener = None


def _prune(folder: Path, pattern: str, keep: int) -> None:
    try:
        files = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime)
        for p in files[:-keep] if keep > 0 else []:
            p.unlink(missing_ok=True)
    except Exception:
        pass


# --- metrics -----------------------------------------------------------------
def jsonl(name: str, rec: dict) -> None:
    """Queue one metrics row for logs/metrics/<name>.jsonl (non-blocking)."""
    if not config.LOG_METRICS:
        return
    row = dict(rec)
    row.setdefault("t", time.strftime("%Y-%m-%d %H:%M:%S"))
    row.setdefault("run", RUN_STAMP)
    _jsonl_q.put((METRICS_DIR / f"{name}.jsonl", row))


def _jsonl_writer() -> None:
    while True:
        path, row = _jsonl_q.get()
        if not row and str(path) == "":
            return
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass


# --- environment snapshot ----------------------------------------------------
def environment_snapshot(extra: dict | None = None) -> None:
    """Write logs/install/environment-<stamp>.txt in a background thread."""
    def work():
        lines = [f"ORA Chatterbox v{config.VERSION} — environment snapshot",
                 time.strftime("%Y-%m-%d %H:%M:%S"), ""]
        lines += ["[python]", f"  executable   {sys.executable}",
                  f"  version      {sys.version.split()[0]}",
                  f"  platform     {sys.platform}", ""]
        try:
            import torch
            lines += ["[torch / gpu]", f"  torch        {torch.__version__}",
                      f"  cuda build   {torch.version.cuda}",
                      f"  available    {torch.cuda.is_available()}"]
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                free, total = torch.cuda.mem_get_info(0)
                lines += [f"  device       {p.name}",
                          f"  capability   sm_{p.major}{p.minor}",
                          f"  vram         {(total-free)/2**30:.2f} used / {total/2**30:.2f} GB"]
        except Exception as exc:
            lines += ["[torch / gpu]", f"  unavailable: {exc}"]
        lines += ["", "[ora config]"]
        for k, v in sorted(config.snapshot().items()):
            s = str(v)
            lines.append(f"  {k:<26} {s[:60] + ('…' if len(s) > 60 else '')}")
        if extra:
            lines += ["", "[runtime]"]
            for k, v in extra.items():
                lines.append(f"  {k:<26} {v}")
        ov = [k for k in os.environ if k.startswith("ORA_")]
        lines += ["", "[ORA_* overrides]"] + ([f"  {k}={os.environ[k]}" for k in ov] or ["  (none)"])
        try:
            path = INSTALL_DIR / f"environment-{RUN_STAMP}.txt"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            (INSTALL_DIR / "environment-latest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            _prune(INSTALL_DIR, "environment-2*.txt", config.LOG_KEEP_RUNS)
            _prune(INSTALL_DIR, "pip-*.log", 3)                       # setup.bat logs run to 35 MB each
            _prune(LOG_DIR / "debug" / "clause0", "*.wav", max(config.TTS_DEBUG_CLAUSE0, 10))   # was 13 MB
        except Exception:
            pass
    threading.Thread(target=work, name="ora-envsnap", daemon=True).start()
