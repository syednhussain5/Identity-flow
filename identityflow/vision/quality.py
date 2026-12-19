"""
Face image quality assessment (FIQA).

A bad embedding is worse than no embedding: one blurry, profile-view sample can
push a returning visitor below the match threshold and create a duplicate ID.
So every face is scored before it is embedded, and only good samples are used.

Signals (all cheap, no extra network):
  * size      - shorter side of the detection box
  * sharpness - variance of the Laplacian on the *aligned* 112x112 crop, i.e. the
                detail actually available at the recogniser's input resolution
                (a 30 px face upsampled to 112 px scores low - correctly, because
                ArcFace can't extract much identity from it either)
  * pose      - yaw / pitch proxies from the 5 landmarks after removing roll
  * exposure  - mean luminance of the aligned crop
  * detector confidence
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

# Template ratio of (nose_y - eye_y) / (mouth_y - eye_y) for a frontal face.
_FRONTAL_PITCH_RATIO = 0.494


@dataclass
class FaceQuality:
    score: float
    size: float
    blur_var: float
    yaw: float
    pitch: float
    brightness: float
    passed: bool
    reason: str = ""


def pose_from_landmarks(lm: np.ndarray):
    """Return (yaw, pitch) proxies. 0 is frontal; |yaw| ~ 0.5 is near profile."""
    le, re, nose, lm_, rm = lm.astype(np.float64)
    eye_vec = re - le
    d = np.linalg.norm(eye_vec)
    if d < 1e-6:
        return 1.0, 1.0
    # Rotate everything so the eye line is horizontal (removes in-plane roll).
    c, s = eye_vec / d
    R = np.array([[c, s], [-s, c]])
    pts = (lm.astype(np.float64) - le) @ R.T
    le_, re_, n_, ml_, mr_ = pts
    eye_mid_x = (le_[0] + re_[0]) / 2
    yaw = (n_[0] - eye_mid_x) / d
    eye_y = (le_[1] + re_[1]) / 2
    mouth_y = (ml_[1] + mr_[1]) / 2
    span = mouth_y - eye_y
    pitch = ((n_[1] - eye_y) / span - _FRONTAL_PITCH_RATIO) if abs(span) > 1e-6 else 1.0
    return float(yaw), float(pitch)


def _soft(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def assess_quality(aligned_bgr: np.ndarray, det_score: float, min_side: float,
                   landmarks: Optional[np.ndarray], cfg) -> FaceQuality:
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    core = gray[16:96, 16:96]  # skip warp borders and hair/background
    blur_var = float(cv2.Laplacian(core, cv2.CV_64F).var())
    brightness = float(core.mean())
    yaw, pitch = pose_from_landmarks(landmarks) if landmarks is not None else (0.0, 0.0)

    s_size = _soft(min_side, cfg.min_face_px * 0.75, 112.0)
    s_blur = _soft(np.log1p(blur_var), np.log1p(cfg.min_blur_var * 0.5), np.log1p(400.0))
    s_pose = float(np.clip(1.0 - np.hypot(yaw / 0.6, pitch / 0.45), 0.0, 1.0))
    s_light = 1.0 - abs(np.clip((brightness - 128.0) / 110.0, -1, 1)) ** 2
    s_det = float(np.clip(det_score, 0, 1))
    parts = np.array([s_size, s_blur, s_pose, s_light, s_det]) + 1e-3
    weights = np.array([1.0, 1.5, 1.5, 0.5, 1.0])
    score = float(np.exp((weights * np.log(parts)).sum() / weights.sum()))  # weighted geometric mean

    reason = ""
    if min_side < cfg.min_face_px:
        reason = "small"
    elif blur_var < cfg.min_blur_var:
        reason = "blurry"
    elif abs(yaw) > cfg.max_yaw:
        reason = "yaw"
    elif abs(pitch) > cfg.max_pitch:
        reason = "pitch"
    elif score < cfg.min_score:
        reason = "low_score"
    return FaceQuality(score, min_side, blur_var, yaw, pitch, brightness, reason == "", reason)
