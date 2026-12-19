"""Lightweight per-stage latency tracking (exponential moving averages + p95)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Deque, Dict

import numpy as np


class StageTimer:
    def __init__(self, alpha: float = 0.05, window: int = 500):
        self.alpha = alpha
        self._ema: Dict[str, float] = {}
        self._hist: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._counts: Dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()
        self._frame_times: Deque[float] = deque(maxlen=120)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, (time.perf_counter() - t0) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        with self._lock:
            prev = self._ema.get(name)
            self._ema[name] = ms if prev is None else (1 - self.alpha) * prev + self.alpha * ms
            self._hist[name].append(ms)
            self._counts[name] += 1

    def tick_frame(self) -> None:
        with self._lock:
            self._frame_times.append(time.perf_counter())

    @property
    def fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            span = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            out = {}
            for name, ema in self._ema.items():
                hist = np.asarray(self._hist[name])
                out[name] = {
                    "ema_ms": round(ema, 2),
                    "mean_ms": round(float(hist.mean()), 2),
                    "p95_ms": round(float(np.percentile(hist, 95)), 2),
                    "calls": self._counts[name],
                }
            return out
