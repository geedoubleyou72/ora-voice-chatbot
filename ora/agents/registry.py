"""
A6 tool registry — one row per tool: schema · risk class · scope check · plain-words
card line · handler.

Risk classes (G0 decision 3) drive the confirm card and grants:
  read  — looks at something (email, calendar, files, web). "Allow for this run" is offered.
  write — changes something (create event, write/move a file, browser click/type).
  exec  — runs something (shell, launch/close app). Never grantable.

Display names keep the dot ("gmail.read"); the API only accepts [a-zA-Z0-9_-], so the
name Claude sees is the same with dots as underscores ("gmail_read").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

RISKS = ("read", "write", "exec")
_NAME_RX = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")


@dataclass
class Scope:
    """What tools may touch. Filled from Tune › Agents in G3; G1 carries it through."""
    folders: tuple = ()
    apps: tuple = ()
    shell: bool = True
    extra: dict = field(default_factory=dict)


@dataclass
class Tool:
    name: str                                   # "gmail.read"
    description: str                            # what Claude reads
    schema: dict                                # JSON schema of the input
    risk: str                                   # read | write | exec
    handler: Callable[..., Any]                 # (args, scope) → str | dict | list; sync or async
    summary: Callable[[dict], str]              # args → "Read 38 messages in your inbox"
    scope_check: Optional[Callable[[dict, Scope], Optional[str]]] = None   # → reason it's outside scope, or None
    source: str = ""                            # "email" / "web" / "file": results are external content → taint
    timeout_s: Optional[float] = None

    @property
    def api_name(self) -> str:
        return self.name.replace(".", "_")

    def api_schema(self) -> dict:
        return {"name": self.api_name, "description": self.description, "input_schema": self.schema}


class Registry:
    def __init__(self):
        self._by_name: dict[str, Tool] = {}
        self._by_api: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if not _NAME_RX.match(tool.name) or len(tool.api_name) > 64:
            raise ValueError(f"bad tool name {tool.name!r}")
        if tool.risk not in RISKS:
            raise ValueError(f"{tool.name}: risk must be one of {RISKS}, not {tool.risk!r}")
        if not isinstance(tool.schema, dict) or tool.schema.get("type") != "object":
            raise ValueError(f"{tool.name}: input schema must be a JSON object schema")
        if tool.api_name in self._by_api and self._by_api[tool.api_name].name != tool.name:
            raise ValueError(f"{tool.name}: clashes with {self._by_api[tool.api_name].name}")
        self._by_name[tool.name] = tool
        self._by_api[tool.api_name] = tool
        return tool

    def unregister(self, name: str) -> None:
        t = self._by_name.pop(name, None)
        if t:
            self._by_api.pop(t.api_name, None)

    def get(self, name: str) -> Optional[Tool]:
        return self._by_name.get(name) or self._by_api.get(name)

    def names(self) -> list[str]:
        return sorted(self._by_name)

    def schemas(self, names: Optional[list[str]] = None) -> list[dict]:
        pick = self.names() if names is None else [n for n in names if n in self._by_name]
        return [self._by_name[n].api_schema() for n in pick]

    def describe(self, tool: Tool, args: dict) -> str:
        """The card's plain-words line. A broken summary never blocks the ask."""
        try:
            s = str(tool.summary(args or {})).strip()
        except Exception:
            s = ""
        return s or f"Use {tool.name}"


_default: Optional[Registry] = None


def registry() -> Registry:
    global _default
    if _default is None:
        _default = Registry()
    return _default
