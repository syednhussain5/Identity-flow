"""
ByteTrack-style multi-object tracker.

Improvements over the original greedy IoU tracker:
  * Kalman motion prediction (works across detector frame-skips and short occlusions)
  * Optimal assignment (Hungarian / linear_sum_assignment) instead of greedy max-IoU
  * Two-stage association: confident detections first, then low-confidence ones are
    used only to *keep existing tracks alive* (a face turning away often drops to
    0.3 confidence - discarding it is what causes ID fragmentation)
  * Tentative -> confirmed lifecycle, so one-frame false positives never become visitors
  * Lost tracks are kept for `max_age` and can be re-associated
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..vision.detector import Detection
from .kalman import KalmanBoxFilter, xyxy_to_z, z_to_xyxy

TENTATIVE, CONFIRMED, LOST, REMOVED = "tentative", "confirmed", "lost", "removed"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = a[:, None, :]
    b = b[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = iw * ih
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return (inter / np.maximum(area_a + area_b - inter, 1e-6)).astype(np.float32)


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    first_frame: int
    last_seen_frame: int
    state: str = TENTATIVE
    hits: int = 1
    detection: Optional[Detection] = None   # detection matched on the *current* frame, else None
    meta: dict = field(default_factory=dict)

    @property
    def bbox(self) -> np.ndarray:
        return z_to_xyxy(self.mean)

    @property
    def is_confirmed(self) -> bool:
        return self.state == CONFIRMED


class ByteTracker:
    def __init__(self, fps: float = 25.0, max_age_s: float = 1.5, min_hits: int = 3,
                 conf_high: float = 0.5, iou_high: float = 0.3, iou_low: float = 0.5,
                 new_track_conf: float = 0.6):
        self.kf = KalmanBoxFilter()
        self.max_age_frames = max(1, int(round(max_age_s * fps)))
        self.min_hits = min_hits
        self.conf_high = conf_high
        self.iou_high = iou_high
        self.iou_low = iou_low
        self.new_track_conf = new_track_conf
        self.tracks: List[Track] = []
        self._ids = itertools.count(1)
        self.frame_idx = 0
        self.removed_last_update: List[Track] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._ids = itertools.count(1)
        self.frame_idx = 0

    # ── association helpers ──────────────────────────────────────────────
    def _match(self, tracks: List[Track], dets: List[Detection], min_iou: float):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        tb = np.stack([t.bbox for t in tracks])
        db = np.stack([d.bbox for d in dets])
        iou = iou_matrix(tb, db)
        rows, cols = linear_sum_assignment(-iou)
        matches, used_r, used_c = [], set(), set()
        for r, c in zip(rows, cols):
            if iou[r, c] >= min_iou:
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)
        return (matches,
                [i for i in range(len(tracks)) if i not in used_r],
                [j for j in range(len(dets)) if j not in used_c])

    def _apply(self, track: Track, det: Detection) -> None:
        track.mean, track.cov = self.kf.update(track.mean, track.cov, xyxy_to_z(det.bbox))
        track.detection = det
        track.score = det.score
        track.hits += 1
        track.last_seen_frame = self.frame_idx
        if track.state == LOST or (track.state == TENTATIVE and track.hits >= self.min_hits):
            track.state = CONFIRMED

    # ── main entry point ─────────────────────────────────────────────────
    def step(self, detections: Optional[List[Detection]]) -> List[Track]:
        """
        Advance one video frame. Pass `None` on frames where the detector was skipped:
        tracks are only motion-predicted. Returns the tracks visible on this frame.
        """
        self.frame_idx += 1
        self.removed_last_update = []
        for t in self.tracks:
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)
            t.detection = None

        if detections is not None:
            self._associate(detections)

        alive = []
        for t in self.tracks:
            if self.frame_idx - t.last_seen_frame > self.max_age_frames:
                t.state = REMOVED
                self.removed_last_update.append(t)
            else:
                alive.append(t)
        self.tracks = alive
        return [t for t in self.tracks if t.state == CONFIRMED]

    def _associate(self, detections: List[Detection]) -> None:
        high = [d for d in detections if d.score >= self.conf_high]
        low = [d for d in detections if d.score < self.conf_high]

        # Stage 1: every live track vs confident detections.
        pool = [t for t in self.tracks if t.state in (CONFIRMED, LOST, TENTATIVE)]
        m1, un_t, un_d = self._match(pool, high, self.iou_high)
        for ti, di in m1:
            self._apply(pool[ti], high[di])

        # Stage 2: still-unmatched *active* tracks vs low-confidence detections.
        rest = [pool[i] for i in un_t if pool[i].state == CONFIRMED]
        m2, un_t2, _ = self._match(rest, low, self.iou_low)
        for ti, di in m2:
            self._apply(rest[ti], low[di])

        matched_ids = {id(pool[ti]) for ti, _ in m1} | {id(rest[ti]) for ti, _ in m2}
        survivors = []
        for t in self.tracks:
            if id(t) in matched_ids:
                survivors.append(t)
            elif t.state == TENTATIVE:
                continue  # unconfirmed and missed -> most likely a false positive
            else:
                t.state = LOST
                survivors.append(t)
        self.tracks = survivors

        # New tentative tracks from confident, unmatched detections.
        for di in un_d:
            d = high[di]
            if d.score < self.new_track_conf:
                continue
            mean, cov = self.kf.initiate(xyxy_to_z(d.bbox))
            t = Track(next(self._ids), mean, cov, d.score, self.frame_idx, self.frame_idx, detection=d)
            if self.min_hits <= 1:
                t.state = CONFIRMED
            self.tracks.append(t)

    def visible_tracks(self) -> List[Track]:
        return [t for t in self.tracks if t.state == CONFIRMED]
