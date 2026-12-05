"""
A7 key store — the Anthropic API key lives in Windows Credential Manager.

Generic credential "ORA/anthropic" (Control Panel › Credential Manager ›
Windows Credentials), written and read through advapi32 with ctypes — no
`keyring` package. The key is never written to settings.json, never logged,
and never sent to the browser: status() only says whether one is saved.

Off Windows (the headless test VM) the store is in-memory for the process.
A6 G1 reuses this module for its own cloud calls.
"""
from __future__ import annotations

import ctypes
import logging
import re
import sys
import threading
from typing import Optional

log = logging.getLogger("ora.keystore")

ANTHROPIC = "ORA/anthropic"
_USER = "ORA"

CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2
ERROR_NOT_FOUND = 1168
_MAX_BLOB = 2560                       # CRED_MAX_CREDENTIAL_BLOB_SIZE (5 * 512)

_KEY_RX = re.compile(r"sk-ant-[A-Za-z0-9_\-]{6,}")


# ---- Win32 structures (declared without ctypes.wintypes so they import on Linux) ----
class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", ctypes.c_uint32),
        ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p),
        ("LastWritten", FILETIME),
        ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p),
        ("UserName", ctypes.c_wchar_p),
    ]


PCREDENTIALW = ctypes.POINTER(CREDENTIALW)


class SecretError(RuntimeError):
    pass


class CredManStore:
    """advapi32 Cred* wrapper. `dll` / `last_error` are injectable for tests."""
    backend = "credman"

    def __init__(self, dll=None, last_error=None):
        if dll is None:
            dll = ctypes.WinDLL("advapi32", use_last_error=True)          # type: ignore[attr-defined]
            dll.CredWriteW.argtypes = [PCREDENTIALW, ctypes.c_uint32]
            dll.CredWriteW.restype = ctypes.c_int
            dll.CredReadW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                      ctypes.POINTER(PCREDENTIALW)]
            dll.CredReadW.restype = ctypes.c_int
            dll.CredDeleteW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
            dll.CredDeleteW.restype = ctypes.c_int
            dll.CredFree.argtypes = [ctypes.c_void_p]
            dll.CredFree.restype = None
            last_error = ctypes.get_last_error                              # type: ignore[attr-defined]
        self.dll = dll
        self._last_error = last_error or (lambda: 0)

    def get(self, target: str) -> Optional[str]:
        out = PCREDENTIALW()
        if not self.dll.CredReadW(target, CRED_TYPE_GENERIC, 0, ctypes.byref(out)):
            err = self._last_error()
            if err == ERROR_NOT_FOUND:
                return None
            raise SecretError(f"Credential Manager read failed (Windows error {err})")
        try:
            cred = out.contents
            n = int(cred.CredentialBlobSize)
            if n <= 0 or not cred.CredentialBlob:
                return None
            raw = ctypes.string_at(cred.CredentialBlob, n)
        finally:
            self.dll.CredFree(out)
        return raw.decode("utf-8", "replace")

    def set(self, target: str, value: str) -> None:
        blob = value.encode("utf-8")
        if len(blob) > _MAX_BLOB:
            raise SecretError("key is too long for Credential Manager")
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        cred = CREDENTIALW()
        cred.Type = CRED_TYPE_GENERIC
        cred.TargetName = target
        cred.Comment = "ORA Chatterbox — Anthropic API key (A7)"
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
        cred.Persist = CRED_PERSIST_LOCAL_MACHINE
        cred.UserName = _USER
        if not self.dll.CredWriteW(ctypes.byref(cred), 0):
            raise SecretError(f"Credential Manager write failed (Windows error {self._last_error()})")
        ctypes.memset(buf, 0, len(blob))

    def delete(self, target: str) -> bool:
        if self.dll.CredDeleteW(target, CRED_TYPE_GENERIC, 0):
            return True
        err = self._last_error()
        if err == ERROR_NOT_FOUND:
            return False
        raise SecretError(f"Credential Manager delete failed (Windows error {err})")


class MemoryStore:
    backend = "memory"

    def __init__(self):
        self._d: dict[str, str] = {}

    def get(self, target: str) -> Optional[str]:
        return self._d.get(target)

    def set(self, target: str, value: str) -> None:
        self._d[target] = value

    def delete(self, target: str) -> bool:
        return self._d.pop(target, None) is not None


_lock = threading.Lock()
_store = None


def store():
    global _store
    with _lock:
        if _store is None:
            if sys.platform == "win32":
                try:
                    _store = CredManStore()
                except Exception as e:                       # pragma: no cover — Windows without advapi32
                    log.warning("Credential Manager unavailable (%s) — key kept in memory for this run", e)
                    _store = MemoryStore()
            else:
                _store = MemoryStore()
        return _store


def use_store(s) -> None:
    """Swap the backend (tests)."""
    global _store
    with _lock:
        _store = s
    _forget_has()


# O4 #22: escalate.offer_tool() asked Windows Credential Manager on every turn, on the
# event loop. Whether a key exists only changes through set/clear (or a store swap).
_HAS_TTL_S = 60.0
_has = {"v": None, "t": 0.0}


def _forget_has() -> None:
    _has["v"], _has["t"] = None, 0.0


def has_api_key() -> bool:
    import time as _t
    now = _t.monotonic()
    if _has["v"] is None or now - _has["t"] > _HAS_TTL_S:
        _has["v"], _has["t"] = bool(get_api_key()), now
    return bool(_has["v"])


# ---- public API ---------------------------------------------------------------
def clean_key(raw: str) -> str:
    """Trim what people paste (quotes, whitespace, 'x-api-key:' prefixes). Raises on junk."""
    k = (raw or "").strip().strip('"').strip("'").strip()
    for pre in ("x-api-key:", "ANTHROPIC_API_KEY=", "Bearer "):
        if k.lower().startswith(pre.lower()):
            k = k[len(pre):].strip()
    if not k:
        raise SecretError("the key is empty")
    if any(c.isspace() for c in k):
        raise SecretError("the key has spaces in it — paste just the key")
    if not k.isascii():
        raise SecretError("the key has non-ASCII characters — paste just the key")
    if len(k) < 20:
        raise SecretError("that's too short to be an Anthropic API key")
    return k


def looks_like_anthropic(key: str) -> bool:
    return key.startswith("sk-ant-")


def get_api_key() -> Optional[str]:
    try:
        return store().get(ANTHROPIC)
    except SecretError as e:
        log.warning("%s", e)
        return None


def set_api_key(raw: str) -> dict:
    key = clean_key(raw)
    store().set(ANTHROPIC, key)
    _forget_has()
    warn = "" if looks_like_anthropic(key) else "doesn't start with sk-ant- — saved anyway"
    log.info("Anthropic API key saved (%s, %d chars%s)", store().backend, len(key), f"; {warn}" if warn else "")
    return {"saved": True, "backend": store().backend, "warning": warn}


def clear_api_key() -> bool:
    gone = store().delete(ANTHROPIC)
    _forget_has()
    log.info("Anthropic API key %s", "removed" if gone else "was not saved")
    return gone


def status() -> dict:
    """Safe for the UI/health payload — never contains the key."""
    try:
        saved = bool(store().get(ANTHROPIC))
        err = ""
    except SecretError as e:
        saved, err = False, str(e)
    return {"saved": saved, "backend": store().backend, "error": err}


def redact(text: str) -> str:
    """Scrub anything key-shaped (API error bodies can echo headers)."""
    return _KEY_RX.sub("sk-ant-…[redacted]", text or "")
