"""
Constant-velocity Kalman filter in (cx, cy, aspect, height) space (as in SORT/DeepSORT/ByteTrack).

Why it matters here: the detector can run every N frames; on the frames in between
the filter predicts where each face moved, so boxes don't freeze and the next
association uses the predicted position instead of a stale one.
"""

from __future__ import annotations

import numpy as np

_CHI2_95_4DOF = 9.4877


class KalmanBoxFilter:
    def __init__(self, std_pos: float = 1.0 / 20, std_vel: float = 1.0 / 160):
        dt = 1.0
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = dt
        self.H = np.eye(4, 8)
        self.std_pos = std_pos
        self.std_vel = std_vel

    def initiate(self, z: np.ndarray):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
               10 * self.std_vel * h, 10 * self.std_vel * h, 1e-5, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = [self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
             self.std_vel * h, self.std_vel * h, 1e-5, self.std_vel * h]
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(np.square(q))
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]))
        S = self.H @ cov @ self.H.T + r
        K = np.linalg.solve(S, (cov @ self.H.T).T).T
        mean = mean + K @ (z - self.H @ mean)
        cov = cov - K @ S @ K.T
        return mean, cov


def xyxy_to_z(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def z_to_xyxy(z: np.ndarray) -> np.ndarray:
    cx, cy, a, h = z[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)
