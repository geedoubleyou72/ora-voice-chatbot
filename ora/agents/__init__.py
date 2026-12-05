"""
A6 agents — cloud Claude carries out tasks with ORA's tools; every action asks Grant first.

G1 (this): runtime + confirm broker + per-run/monthly budget + audit, headless.
G2 wires it into the session (voice phrases, "go ahead"/"stop", WS cards) with Gmail.
"""
from __future__ import annotations

from typing import Optional

from .audit import Audit
from .broker import Ask, Broker, Decision
from .registry import RISKS, Registry, Scope, Tool, registry
from .runtime import AgentBusy, Run, Runtime

_rt: Optional[Runtime] = None


def runtime(**kw) -> Runtime:
    """The process-wide runtime (created on first use; kw only applies then)."""
    global _rt
    if _rt is None:
        _rt = Runtime(**kw)
    return _rt


def start(task: str, **kw) -> Run:
    return runtime().start(task, **kw)


def status() -> dict:
    rt = runtime()
    return {"runs": rt.status(), "pending": rt.pending(), "tools": rt.registry.names()}


__all__ = ["Ask", "Audit", "AgentBusy", "Broker", "Decision", "RISKS", "Registry", "Run", "Runtime", "Scope",
           "Tool", "registry", "runtime", "start", "status"]
