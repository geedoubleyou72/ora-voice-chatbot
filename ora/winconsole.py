"""A4 O3 — Windows console events (closing the window, Ctrl+Break, log off, shut down).

Without this, closing ORA's console window let Windows kill both processes on
the spot: the voice worker died first ("worker exited unexpectedly"), the
server never ran its shutdown, the last log lines were lost.

Server: a close/logoff/shutdown event asks the server to stop and waits (up to
`budget_s`, Windows allows ~5 s) for the shutdown to finish. Ctrl+Break stops
it without waiting. Ctrl+C is left to Python/uvicorn (SIGINT).
Worker: ignores Ctrl+C/Ctrl+Break and, on close, just waits — the server
stops it over the pipe. Everything here is a no-op off Windows.
"""
from __future__ import annotations

import sys
import threading
from typing import Callable

CTRL_C, CTRL_BREAK, CTRL_CLOSE, CTRL_LOGOFF, CTRL_SHUTDOWN = 0, 1, 2, 5, 6
CLOSING = {CTRL_CLOSE: "console closed", CTRL_LOGOFF: "Windows log off", CTRL_SHUTDOWN: "Windows shutting down"}
_keep: list = []          # ctypes callbacks must outlive the registration


def server_action(event: int) -> tuple[bool, bool, str]:
    """(handled, wait_for_shutdown, reason) for the server process."""
    if event == CTRL_C:
        return False, False, ""                     # SIGINT → uvicorn's own handler
    if event == CTRL_BREAK:
        return True, False, "Ctrl+Break"
    if event in CLOSING:
        return True, True, CLOSING[event]
    return False, False, ""


def worker_action(event: int) -> tuple[bool, bool]:
    """(handled, block) for the voice worker: never die on a console event."""
    if event in (CTRL_C, CTRL_BREAK):
        return True, False
    if event in CLOSING:
        return True, True
    return False, False


def _register(fn) -> bool:
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    cb = proto(fn)
    _keep.append(cb)
    return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(cb, True))


def install_server(request_stop: Callable[[str], None], stopped: threading.Event, budget_s: float = 4.5) -> bool:
    def handler(event):
        handled, wait, reason = server_action(int(event))
        if not handled:
            return False
        try:
            request_stop(reason)
        except Exception:
            pass
        if wait:
            stopped.wait(budget_s)                  # returning lets Windows end the process
        return True
    return _register(handler)


def install_worker(budget_s: float = 4.8) -> bool:
    gone = threading.Event()                        # never set: the process ends under us when the server says quit
    def handler(event):
        handled, block = worker_action(int(event))
        if block:
            gone.wait(budget_s)
        return handled
    return _register(handler)
