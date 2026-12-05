"""
A6 audit trail — logs/agents.jsonl, one line per event (run start/end, every model step,
every ask + answer, every tool call). Key-shaped text is redacted on the whole line;
long strings are clipped so tool output never balloons the file.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

from .. import keystore

log = logging.getLogger("ora.agents")

CLIP = 400


def _clip(v: Any, n: int = CLIP) -> Any:
    if isinstance(v, str):
        return v if len(v) <= n else v[:n] + f"… [+{len(v) - n} chars]"
    if isinstance(v, dict):
        return {str(k): _clip(x, n) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        out = [_clip(x, n) for x in list(v)[:50]]
        if len(v) > 50:
            out.append(f"… [+{len(v) - 50} items]")
        return out
    if isinstance(v, (int, float, bool)) or v is None:
        return v
    return _clip(str(v), n)


class Audit:
    def __init__(self, path: Optional[Path] = None, clock=time.time):
        if path is None:
            from .. import log as _log
            path = _log.LOG_DIR / "agents.jsonl"
        self.path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()

    def write(self, event: str, **fields) -> dict:
        now = self._clock()
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)), "event": event,
               **{k: _clip(v) for k, v in fields.items()}}
        line = keystore.redact(json.dumps(row, ensure_ascii=False, default=str))
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception as e:
                log.error("agents audit write failed (%s): %s", e, event)
        return json.loads(line)

    def tail(self, n: int = 50) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
        except Exception:
            return []
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
        return out
