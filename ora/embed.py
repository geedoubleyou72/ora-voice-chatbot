"""
A10 — sentence embeddings for recall, and the in-RAM vector index.

Model: BAAI/bge-small-en-v1.5 (384-d, 33M params) through the torch +
transformers that are already installed (SpeechBrain loads torch in this
process) — no new packages. Weights (~130 MB) come from the Hugging Face
cache; the first use downloads them, preflight pre-fetches them.

Loading is lazy and happens off the voice loop (memory.py's background
worker). If anything fails the embedder stays disabled and recall falls back
to keyword search — it never takes a turn down.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import config

log = logging.getLogger("ora.embed")

# bge v1.5: queries get this instruction, stored passages don't
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_id() -> str:
    return getattr(config, "EMBED_MODEL", "BAAI/bge-small-en-v1.5")


class Embedder:
    def __init__(self, model: Optional[str] = None):
        self.model_name = model or model_id()
        self.device = "cpu"
        self.dim = 0
        self.ready = False
        self.failed: Optional[str] = None
        self._tok = None
        self._model = None
        self._lock = threading.Lock()        # one forward pass at a time

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        """Blocking load. Safe to call repeatedly; returns ready."""
        if self.ready or self.failed:
            return self.ready
        with self._lock:
            if self.ready or self.failed:
                return self.ready
            t0 = time.perf_counter()
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
                want = getattr(config, "EMBED_DEVICE", "auto")
                self.device = "cuda" if (want in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
                try:
                    self._tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                    self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
                except Exception:
                    log.info("embedder: %s not cached yet — downloading (~130 MB, once)", self.model_name)
                    self._tok = AutoTokenizer.from_pretrained(self.model_name)
                    self._model = AutoModel.from_pretrained(self.model_name)
                self._model.eval().to(self.device)
                if self.device == "cuda":
                    self._model.half()
                self.dim = int(self._model.config.hidden_size)
                self.ready = True
                log.info("embedder: %s on %s, %d-d, loaded in %.0f ms",
                         self.model_name, self.device, self.dim, (time.perf_counter() - t0) * 1000)
            except Exception as exc:
                self.failed = f"{type(exc).__name__}: {exc}"
                log.warning("embedder unavailable (%s) — recall uses keyword search only", self.failed)
        return self.ready

    # ---------------------------------------------------------------- encode
    def encode(self, texts: Sequence[str], *, query: bool = False, batch: int = 32) -> np.ndarray:
        """→ float32 [n, dim], L2-normalised (CLS pooling, as bge expects)."""
        if not self.load():
            raise RuntimeError(self.failed or "embedder not ready")
        import torch
        out: List[np.ndarray] = []
        texts = [(QUERY_PREFIX + t) if query else t for t in texts]
        with self._lock, torch.inference_mode():
            for i in range(0, len(texts), batch):
                enc = self._tok(list(texts[i:i + batch]), padding=True, truncation=True, max_length=512,
                                return_tensors="pt").to(self.device)
                cls = self._model(**enc).last_hidden_state[:, 0]
                cls = torch.nn.functional.normalize(cls.float(), p=2, dim=1)
                out.append(cls.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, self.dim), dtype=np.float32)

    def encode_one(self, text: str, *, query: bool = False) -> np.ndarray:
        return self.encode([text], query=query)[0]


def turn_text(user: str, assistant: str) -> str:
    """What a stored exchange is embedded as."""
    return f"Grant: {user}\nORA: {assistant}"


def vector_text(row: dict, prev_assistant: Optional[str] = None) -> str:
    """What a stored row is embedded as. An interview answer is paired with
    the question it answered (the previous row's ORA line), not the next one."""
    prev = prev_assistant if prev_assistant is not None else row.get("prev_assistant")
    if row.get("source") == "interview" and prev:
        return f"ORA asked: {prev}\nGrant: {row.get('user', '')}"
    return turn_text(row.get("user", ""), row.get("assistant", ""))


class VectorIndex:
    """All vectors of one kind in RAM. 10k turns × 384-d ≈ 15 MB; a search is
    one matrix-vector product (a few ms)."""

    def __init__(self, ids: Optional[np.ndarray] = None, mat: Optional[np.ndarray] = None):
        self._lock = threading.Lock()
        if ids is None or mat is None or not len(ids):
            ids, mat = np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        self.ids, self.mat = ids, mat

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray]:
        """(ids, mat) taken together under the lock — O4 #11: reading the two attributes
        separately while add() swapped them gave a mismatched pair (IndexError, recall lost)."""
        with self._lock:
            return self.ids, self.mat

    def replace(self, ids: np.ndarray, mat: np.ndarray) -> None:
        with self._lock:
            self.ids, self.mat = ids, mat

    def add(self, ids: Sequence[int], vecs: np.ndarray) -> None:
        if not len(ids):
            return
        vecs = np.asarray(vecs, dtype=np.float32).reshape(len(ids), -1)
        with self._lock:
            keep = ~np.isin(self.ids, np.asarray(ids, dtype=np.int64)) if len(self.ids) else None
            ids0 = self.ids[keep] if keep is not None else self.ids
            mat0 = self.mat[keep] if keep is not None else self.mat
            if mat0.size and mat0.shape[1] != vecs.shape[1]:
                ids0, mat0 = np.zeros(0, dtype=np.int64), np.zeros((0, vecs.shape[1]), dtype=np.float32)
            self.ids = np.concatenate([ids0, np.asarray(ids, dtype=np.int64)])
            self.mat = np.vstack([mat0, vecs]) if mat0.size else vecs.copy()

    def remove(self, ids: Sequence[int]) -> None:
        with self._lock:
            if len(self.ids):
                keep = ~np.isin(self.ids, np.asarray(list(ids), dtype=np.int64))
                self.ids, self.mat = self.ids[keep], self.mat[keep]

    def search(self, q: np.ndarray, k: int = 20) -> List[Tuple[int, float]]:
        with self._lock:
            ids, mat = self.ids, self.mat
        if not len(ids) or mat.shape[1] != q.shape[-1]:
            return []
        scores = mat @ q.astype(np.float32)
        k = min(k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(ids[i]), float(scores[i])) for i in top]
