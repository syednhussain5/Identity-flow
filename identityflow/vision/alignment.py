"""
Face alignment to the canonical ArcFace 112x112 template.

ArcFace was trained on faces warped so that the eyes, nose and mouth corners land
on fixed pixel positions. Feeding it an un-aligned bbox crop (what the original
project did) costs several points of verification accuracy. We estimate the
least-squares similarity transform (rotation + uniform scale + translation)
from the 5 detected landmarks to the template with Umeyama's closed-form method.
"""

from __future__ import annotations

import cv2
import numpy as np

# Canonical landmark positions for a 112x112 ArcFace input:
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return the 2x3 similarity matrix M minimising ||M @ [src;1] - dst||^2."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s_c, d_c = src - mu_s, dst - mu_d
    cov = d_c.T @ s_c / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # avoid reflections
        D[1, 1] = -1
    R = U @ D @ Vt
    var_s = (s_c ** 2).sum() / n
    scale = np.trace(np.diag(S) @ D) / var_s if var_s > 0 else 1.0
    t = mu_d - scale * R @ mu_s
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M


def align_face(image: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp a face to the canonical template. `landmarks` is (5, 2) in image pixels."""
    dst = ARCFACE_TEMPLATE * (size / 112.0)
    M = umeyama_similarity(landmarks, dst)
    return cv2.warpAffine(image, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)


def crop_for_attributes(image: np.ndarray, bbox, size: int = 96) -> np.ndarray:
    """Centered square crop at 1.5x the bbox, the framing the InsightFace gender/age model expects."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    scale = size / (max(x2 - x1, y2 - y1) * 1.5)
    M = np.array([[scale, 0, size / 2 - scale * cx], [0, scale, size / 2 - scale * cy]], dtype=np.float32)
    return cv2.warpAffine(image, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
