"""
A6 confirm broker — every tool call waits here for Grant (G0: "confirm before every action").

    decision = await broker.request(run, tool, args, summary)

Answers come from the WS card (Allow / Allow for this run / Deny), keys (Y / R / N) or
voice ("go ahead" / "stop") — all three call allow() / deny(). No answer in
AGENT_CONFIRM_TIMEOUT_S → timeout = no, nothing runs.

Grants (G0 decision 3 + Q3):
  · "Allow for this run" — read tools only; later calls of the same tool in that run skip the card.
  · workflow read-grants — a saved workflow's listed read steps, honoured on scheduled runs only.
  · write / exec always ask; exec can never be granted, per run or per workflow.
Taint (decision 4): once a run has read external content, every non-read card carries
"asked after reading <source>".
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .. import config

log = logging.getLogger("ora.agents")

_ids = itertools.count(1)


@dataclass
class Ask:
    id: str
    run_id: str
    tool: str
    risk: str
    summary: str
    args: dict
    tainted_by: list
    grantable: bool
    created: float
    deadline: float
    state: str = "pending"          # pending | allowed | denied | timeout | cancelled
    via: str = ""                   # ws | keys | voice | run-grant | workflow-grant
    for_run: bool = False
    future: Optional[asyncio.Future] = field(default=None, repr=False)

    def card(self) -> dict:
        """What the ask card (and the WS) gets. Args are already clipped by the runtime."""
        return {"id": self.id, "run": self.run_id, "tool": self.tool, "risk": self.risk,
                "summary": self.summary, "args": self.args, "taint": list(self.tainted_by),
                "grantable": self.grantable, "state": self.state, "via": self.via,
                "seconds_left": max(0, int(round(self.deadline - time.monotonic()))) if self.state == "pending" else 0}


@dataclass
class Decision:
    allowed: bool
    how: str                         # allowed | run-grant | workflow-grant | denied | timeout | cancelled
    ask_id: str = ""
    waited_ms: int = 0


class Broker:
    def __init__(self, *, timeout_s: Optional[float] = None, on_change: Optional[Callable[[str, Ask], None]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self._timeout = timeout_s
        self.on_change = on_change
        self.clock = clock
        self._pending: dict[str, Ask] = {}

    @property
    def timeout_s(self) -> float:
        return float(self._timeout if self._timeout is not None else getattr(config, "AGENT_CONFIRM_TIMEOUT_S", 120.0))

    # ---- asking -----------------------------------------------------------
    async def request(self, run, tool, args: dict, summary: str) -> Decision:
        """run: needs .id, .grants (set), .read_grants (set), .scheduled, .tainted_by (list)."""
        if tool.risk == "read":
            if tool.name in run.grants:
                return Decision(True, "run-grant")
            if run.scheduled and tool.name in run.read_grants:
                return Decision(True, "workflow-grant")
        now = self.clock()
        ask = Ask(id=f"ask-{next(_ids)}", run_id=run.id, tool=tool.name, risk=tool.risk, summary=summary,
                  args=args, tainted_by=list(run.tainted_by) if tool.risk != "read" else [],
                  grantable=tool.risk == "read", created=now, deadline=time.monotonic() + self.timeout_s,
                  future=asyncio.get_running_loop().create_future())
        self._pending[ask.id] = ask
        self._emit("ask", ask)
        try:
            await asyncio.wait_for(asyncio.shield(ask.future), timeout=self.timeout_s)
        except asyncio.TimeoutError:
            if ask.state == "pending":
                ask.state, ask.via = "timeout", "timeout"
        except asyncio.CancelledError:
            if ask.state == "pending":
                ask.state, ask.via = "cancelled", "cancel"
                self._pending.pop(ask.id, None)
                self._emit("resolved", ask)
            raise
        self._pending.pop(ask.id, None)
        if ask.state == "timeout":
            self._emit("resolved", ask)
        waited = int((self.clock() - now) * 1000)
        if ask.state == "allowed":
            if ask.for_run and ask.grantable:
                run.grants.add(tool.name)
            return Decision(True, "allowed", ask.id, waited)
        return Decision(False, ask.state, ask.id, waited)

    # ---- answering --------------------------------------------------------
    def pending(self, run_id: Optional[str] = None) -> list[Ask]:
        return [a for a in self._pending.values() if run_id is None or a.run_id == run_id]

    def _pick(self, ask_id: Optional[str]) -> Optional[Ask]:
        if ask_id:
            return self._pending.get(ask_id)
        return min(self._pending.values(), key=lambda a: a.created, default=None)   # oldest first

    def allow(self, ask_id: Optional[str] = None, *, for_run: bool = False, via: str = "ws") -> bool:
        a = self._pick(ask_id)
        if a is None or a.state != "pending":
            return False
        if for_run and not a.grantable:
            log.info("agents: %s asked 'allow for this run' on a %s tool — allowing once only", a.id, a.risk)
            for_run = False
        a.state, a.via, a.for_run = "allowed", via, for_run
        self._resolve(a)
        return True

    def deny(self, ask_id: Optional[str] = None, *, via: str = "ws") -> bool:
        a = self._pick(ask_id)
        if a is None or a.state != "pending":
            return False
        a.state, a.via = "denied", via
        self._resolve(a)
        return True

    def cancel_run(self, run_id: str) -> int:
        n = 0
        for a in list(self._pending.values()):
            if a.run_id == run_id and a.state == "pending":
                a.state, a.via = "cancelled", "cancel"
                self._resolve(a)
                n += 1
        return n

    def _resolve(self, a: Ask) -> None:
        self._pending.pop(a.id, None)
        if a.future is not None and not a.future.done():
            a.future.set_result(a.state)
        self._emit("resolved", a)

    def _emit(self, kind: str, a: Ask) -> None:
        if self.on_change:
            try:
                self.on_change(kind, a)
            except Exception as e:
                log.warning("agents: confirm listener failed (%s)", e)
