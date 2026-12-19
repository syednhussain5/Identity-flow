"""
Identity gallery: every known person is represented by several diverse exemplar
embeddings (different poses / lighting), stored in one contiguous float32 matrix.

Search is a single matrix-vector product (N_exemplars x 512) followed by a
per-identity max (`np.maximum.at`), instead of the original Python loop over
identities. On a laptop CPU this is ~1 ms for 50k exemplars; for millions you
would swap this class for a FAISS / HNSW index with the same interface.
"""

from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


class IdentityGallery:
    def __init__(self, dim: int = 512, max_exemplars: int = 10, diversity: float = 0.85):
        self.dim = dim
        self.max_exemplars = max_exemplars
        self.diversity = diversity
        self._emb = np.zeros((0, dim), np.float32)
        self._owner = np.zeros((0,), np.int64)
        self._ids: List[str] = []
        self._index: Dict[str, int] = {}
        self._lock = threading.RLock()

    # ── basic properties ────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, identity_id: str) -> bool:
        return identity_id in self._index

    @property
    def num_exemplars(self) -> int:
        return len(self._owner)

    def ids(self) -> List[str]:
        with self._lock:
            return list(self._ids)

    def exemplars(self, identity_id: str) -> np.ndarray:
        with self._lock:
            idx = self._index.get(identity_id)
            if idx is None:
                return np.zeros((0, self.dim), np.float32)
            return self._emb[self._owner == idx].copy()

    def prototype(self, identity_id: str) -> Optional[np.ndarray]:
        ex = self.exemplars(identity_id)
        if len(ex) == 0:
            return None
        p = ex.mean(0)
        return p / max(np.linalg.norm(p), 1e-6)

    # ── mutation ────────────────────────────────────────────────────────
    def add_identity(self, identity_id: str, embeddings: np.ndarray) -> np.ndarray:
        """Register a new identity. Returns the exemplars actually kept (diversity-filtered)."""
        with self._lock:
            if identity_id in self._index:
                raise KeyError(f"duplicate identity {identity_id}")
            self._index[identity_id] = len(self._ids)
            self._ids.append(identity_id)
            return self._add_diverse(identity_id, embeddings)

    def add_exemplars(self, identity_id: str, embeddings: np.ndarray) -> np.ndarray:
        with self._lock:
            if identity_id not in self._index:
                return np.zeros((0, self.dim), np.float32)
            return self._add_diverse(identity_id, embeddings)

    def _add_diverse(self, identity_id: str, embeddings: np.ndarray) -> np.ndarray:
        idx = self._index[identity_id]
        kept = []
        for e in np.atleast_2d(embeddings).astype(np.float32):
            current = self._emb[self._owner == idx]
            if len(current) and float((current @ e).max()) >= self.diversity:
                continue  # near-duplicate of something we already have
            if len(current) >= self.max_exemplars:
                self._replace_most_redundant(idx, e)
            else:
                self._emb = np.vstack([self._emb, e[None]])
                self._owner = np.append(self._owner, idx)
            kept.append(e)
        return np.asarray(kept, np.float32).reshape(-1, self.dim)

    def _replace_most_redundant(self, idx: int, e: np.ndarray) -> None:
        rows = np.flatnonzero(self._owner == idx)
        sub = self._emb[rows]
        sims = sub @ sub.T
        np.fill_diagonal(sims, -1)
        self._emb[rows[int(sims.max(1).argmax())]] = e

    def remove(self, identity_id: str) -> None:
        with self._lock:
            idx = self._index.pop(identity_id, None)
            if idx is None:
                return
            keep = self._owner != idx
            self._emb, self._owner = self._emb[keep], self._owner[keep]
            self._ids.pop(idx)
            self._owner[self._owner > idx] -= 1
            self._index = {fid: i for i, fid in enumerate(self._ids)}

    def merge(self, src: str, dst: str) -> None:
        """Fold identity `src` into `dst` (used by the offline de-duplication job)."""
        with self._lock:
            ex = self.exemplars(src)
            self.remove(src)
            self._add_diverse(dst, ex)

    # ── search ──────────────────────────────────────────────────────────
    def scores(self, query: np.ndarray) -> np.ndarray:
        """Best cosine similarity of `query` to each identity (max over its exemplars)."""
        with self._lock:
            best = np.full(len(self._ids), -1.0, np.float32)
            if len(self._owner):
                np.maximum.at(best, self._owner, self._emb @ query.astype(np.float32))
            return best

    def search(self, query: np.ndarray, k: int = 2,
               exclude: Optional[Set[str]] = None) -> List[Tuple[str, float]]:
        with self._lock:
            best = self.scores(query)
            if exclude:
                for fid in exclude:
                    i = self._index.get(fid)
                    if i is not None:
                        best[i] = -1.0
            if len(best) == 0:
                return []
            k = min(k, len(best))
            top = np.argpartition(-best, k - 1)[:k]
            top = top[np.argsort(-best[top])]
            return [(self._ids[i], float(best[i])) for i in top if best[i] > -1.0]

    def score_identity(self, query: np.ndarray, identity_id: str) -> float:
        ex = self.exemplars(identity_id)
        return float((ex @ query).max()) if len(ex) else -1.0

    def load(self, items: Iterable[Tuple[str, np.ndarray]]) -> None:
        """Bulk-load (identity_id, exemplars) pairs from storage without diversity filtering."""
        with self._lock:
            embs, owners = [self._emb], [self._owner]
            for fid, ex in items:
                ex = np.atleast_2d(ex).astype(np.float32)
                if fid in self._index or len(ex) == 0:
                    continue
                self._index[fid] = len(self._ids)
                self._ids.append(fid)
                embs.append(ex[: self.max_exemplars])
                owners.append(np.full(min(len(ex), self.max_exemplars), self._index[fid], np.int64))
            self._emb = np.vstack(embs)
            self._owner = np.concatenate(owners)
