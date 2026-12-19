"""
Track-level identity resolution.

The original system decided "new vs known" from the very first embedding of a
track with a single threshold. That is the main source of duplicate visitors:
one bad frame (blur, side view) -> similarity just under threshold -> new ID.

Here a track accumulates evidence before deciding:

  1. Only quality-gated samples are embedded, every `embed_interval` frames.
  2. The track template is the quality-weighted mean of its unit embeddings
     (averaging cancels per-frame noise; genuine similarity goes up, impostor
     similarity stays flat - see tools/calibrate_threshold.py).
  3. Decision with two thresholds (a "reject option"):
        s >= match_threshold           -> returning visitor
        s <  new_threshold             -> new visitor
        in between                     -> undecided, keep collecting samples
     After `max_samples` the gray zone is resolved at the midpoint.
  4. Cannot-link constraint: two tracks visible in the same frame are different
     people, so identities held by other on-screen tracks are excluded.
  5. Re-verification: after assignment the track keeps sampling sparsely; if the
     recent template stops matching the assigned identity, the tracker probably
     swapped two people, and the track is re-resolved.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Set

import numpy as np

from .gallery import IdentityGallery

log = logging.getLogger(__name__)

MATCH, NEW, SWITCH = "match", "new", "switch"


@dataclass
class Sample:
    embedding: np.ndarray
    weight: float
    quality: float
    frame_idx: int


@dataclass
class TrackEvidence:
    samples: List[Sample] = field(default_factory=list)
    post_samples: List[Sample] = field(default_factory=list)   # collected after the decision
    identity_id: Optional[str] = None
    is_new: bool = False
    decision_score: float = 0.0
    last_sample_frame: int = -10 ** 9
    best_quality: float = -1.0
    best_face_crop: Optional[np.ndarray] = None     # loose BGR crop for thumbnails / events
    best_attr_crop: Optional[np.ndarray] = None     # 96x96 crop for the gender/age model
    rejected: dict = field(default_factory=dict)    # quality-gate rejection reasons (diagnostics)

    @property
    def decided(self) -> bool:
        return self.identity_id is not None

    def template(self, post: bool = False) -> Optional[np.ndarray]:
        src = self.post_samples if post else self.samples
        if not src:
            return None
        w = np.array([s.weight for s in src], np.float32)
        e = np.stack([s.embedding for s in src])
        t = (w[:, None] * e).sum(0)
        return t / max(float(np.linalg.norm(t)), 1e-6)

    def top_embeddings(self, k: int) -> np.ndarray:
        best = sorted(self.samples + self.post_samples, key=lambda s: -s.quality)[:k]
        return np.stack([s.embedding for s in best]) if best else np.zeros((0, 512), np.float32)


@dataclass
class Decision:
    kind: str
    track_id: int
    identity_id: Optional[str]
    score: float
    n_samples: int
    previous_identity: Optional[str] = None


class IdentityResolver:
    def __init__(self, gallery: IdentityGallery, cfg):
        self.gallery = gallery
        self.cfg = cfg
        self.evidence: dict[int, TrackEvidence] = {}

    # ── sampling policy ─────────────────────────────────────────────────
    def get(self, track_id: int) -> TrackEvidence:
        ev = self.evidence.get(track_id)
        if ev is None:
            ev = self.evidence[track_id] = TrackEvidence()
        return ev

    def wants_sample(self, track_id: int, frame_idx: int) -> bool:
        ev = self.get(track_id)
        if not ev.decided:
            interval, cap = self.cfg.embed_interval, self.cfg.max_samples
            n = len(ev.samples)
        else:  # sparse sampling after the decision: verification + gallery enrichment
            interval, cap = self.cfg.embed_interval * 5, self.cfg.max_samples
            n = len(ev.post_samples)
        return n < cap and frame_idx - ev.last_sample_frame >= interval

    def add_sample(self, track_id: int, emb: np.ndarray, quality: float, feat_norm: float,
                   frame_idx: int, face_crop=None, attr_crop=None) -> None:
        ev = self.get(track_id)
        # Weight = FIQA score x a soft feature-norm term (MagFace-style recognisability).
        norm_w = float(np.clip((feat_norm - 10.0) / 15.0, 0.2, 1.0))
        s = Sample(emb, quality * norm_w, quality, frame_idx)
        (ev.post_samples if ev.decided else ev.samples).append(s)
        ev.last_sample_frame = frame_idx
        if quality > ev.best_quality:
            ev.best_quality = quality
            if face_crop is not None:
                ev.best_face_crop = face_crop
            if attr_crop is not None:
                ev.best_attr_crop = attr_crop

    def note_rejection(self, track_id: int, reason: str, frame_idx: int) -> None:
        ev = self.get(track_id)
        ev.rejected[reason] = ev.rejected.get(reason, 0) + 1
        ev.last_sample_frame = frame_idx - self.cfg.embed_interval + 1  # retry next frame

    # ── decisions ───────────────────────────────────────────────────────
    def try_decide(self, track_id: int, exclude: Set[str], force: bool = False) -> Optional[Decision]:
        ev = self.get(track_id)
        if ev.decided:
            return self._reverify(track_id, ev, exclude)
        n = len(ev.samples)
        if n == 0 or (n < self.cfg.min_samples and not force):
            return None
        t = ev.template()
        hits = self.gallery.search(t, k=1, exclude=exclude)
        best_id, s1 = hits[0] if hits else (None, -1.0)
        mid = (self.cfg.match_threshold + self.cfg.new_threshold) / 2
        exhausted = force or n >= self.cfg.max_samples

        if best_id is not None and (s1 >= self.cfg.match_threshold or (exhausted and s1 >= mid)):
            return self._assign(track_id, ev, MATCH, best_id, s1, n)
        if s1 < self.cfg.new_threshold or exhausted:
            if force and n < 2:
                return None  # a single sample is too weak to create a new identity
            return self._assign(track_id, ev, NEW, None, s1, n)
        return None  # gray zone: wait for more evidence

    def _assign(self, track_id, ev, kind, identity_id, score, n) -> Decision:
        ev.is_new = kind == NEW
        ev.decision_score = score
        ev.identity_id = identity_id  # NEW: filled in by the pipeline once an id is minted
        log.debug("track %d -> %s %s (s=%.3f, n=%d)", track_id, kind, identity_id, score, n)
        return Decision(kind, track_id, identity_id, score, n)

    def _reverify(self, track_id: int, ev: TrackEvidence, exclude: Set[str]) -> Optional[Decision]:
        n = len(ev.post_samples)
        if n == 0 or n % self.cfg.reverify_every != 0:
            return None
        t = ev.template(post=True)
        s = self.gallery.score_identity(t, ev.identity_id)
        if s >= self.cfg.new_threshold:
            return None
        # The recent face no longer matches: likely a tracker identity switch.
        prev = ev.identity_id
        log.info("track %d: identity switch suspected (%s, s=%.3f) - re-resolving", track_id, prev, s)
        ev.samples, ev.post_samples = ev.post_samples, []
        ev.identity_id, ev.is_new = None, False
        ev.best_quality, ev.best_face_crop, ev.best_attr_crop = -1.0, None, None
        return Decision(SWITCH, track_id, None, s, n, previous_identity=prev)

    def drop(self, track_id: int) -> Optional[TrackEvidence]:
        return self.evidence.pop(track_id, None)

    def reset(self) -> None:
        self.evidence.clear()
