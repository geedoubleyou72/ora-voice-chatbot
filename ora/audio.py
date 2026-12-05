"""
Wire format and small PCM helpers shared by the server, the TTS worker and
(by convention) the browser worklets.

Server → browser binary frame:
    u32 turn_id | u32 seq | u8 kind | u8 flags | u16 reserved | int16 PCM…
    kind: 1 = audio (24 kHz mono int16), 2 = end-of-turn marker (no PCM)
Browser → server binary frame: raw int16 PCM, 16 kHz mono, 512-sample frames.
"""
from __future__ import annotations

import struct

import numpy as np

HEADER = struct.Struct("<IIBBH")
HEADER_SIZE = HEADER.size          # 12 bytes
KIND_AUDIO = 1
KIND_END = 2


def pack(turn: int, seq: int, pcm: bytes, kind: int = KIND_AUDIO, flags: int = 0) -> bytes:
    return HEADER.pack(turn & 0xFFFFFFFF, seq & 0xFFFFFFFF, kind, flags, 0) + pcm


def unpack(frame: bytes) -> tuple[int, int, int, int, bytes]:
    turn, seq, kind, flags, _ = HEADER.unpack_from(frame, 0)
    return turn, seq, kind, flags, frame[HEADER_SIZE:]


def f32_to_i16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.clip(x * 32767.0, -32768, 32767).astype(np.int16)


def edge_fade(x: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """Short linear fade in/out so clause boundaries never click."""
    n = int(sr * ms / 1000.0)
    if n <= 0 or x.size < 2 * n:
        return x
    x = np.array(x, dtype=np.float32, copy=True)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def trim_bounds(x: np.ndarray, sr: int, thresh: float = 0.004, keep_ms: float = 40.0,
                lead_keep_ms: float | None = None) -> tuple[int, int]:
    """(lo, hi) sample bounds trim_silence() keeps."""
    if x.size == 0:
        return 0, 0
    idx = np.nonzero(np.abs(x) > thresh)[0]
    if idx.size == 0:
        return 0, min(x.size, int(sr * 0.05))
    lead = int(sr * (keep_ms if lead_keep_ms is None else lead_keep_ms) / 1000.0)
    tail = int(sr * keep_ms / 1000.0)
    return max(0, int(idx[0]) - lead), min(x.size, int(idx[-1]) + tail)


def ensure_lead(x: np.ndarray, sr: int, ms: float, thresh: float = 0.004) -> tuple[np.ndarray, float]:
    """Guarantee `ms` of real silence before the first sound. Turbo often starts
    speaking ~20 ms into its render, so trimming alone can't keep a lead; the
    first word then lands on the very first samples, where output devices that
    are still waking up (or anything ramping in) swallow it. Returns (audio, ms added)."""
    if x.size == 0 or ms <= 0:
        return x, 0.0
    idx = np.nonzero(np.abs(x) > thresh)[0]
    have = int(idx[0]) if idx.size else x.size
    need = int(sr * ms / 1000.0) - have
    if need <= 0:
        return x, 0.0
    return np.concatenate([np.zeros(need, dtype=np.float32), np.asarray(x, dtype=np.float32)]), need / sr * 1000.0


def trim_silence(x: np.ndarray, sr: int, thresh: float = 0.004, keep_ms: float = 40.0,
                 lead_keep_ms: float | None = None) -> np.ndarray:
    """Drop leading/trailing digital silence from a synthesized clause; keep a
    short pad so words don't butt together. lead_keep_ms: a longer pad before
    the first sound (a reply's first clause, so soft onsets — h, y, w, f — survive)."""
    lo, hi = trim_bounds(x, sr, thresh, keep_ms, lead_keep_ms)
    return x[lo:hi]
