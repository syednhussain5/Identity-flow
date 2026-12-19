"""Runs the pipeline on a background thread and shares the latest annotated frame with the web UI."""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional

import cv2
import numpy as np

from ..pipeline import Pipeline

log = logging.getLogger(__name__)


class PipelineController:
    def __init__(self, pipeline: Pipeline, jpeg_quality: int = 75):
        self.pipeline = pipeline
        self.jpeg_quality = jpeg_quality
        self._frame_cond = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._seq = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.last_summary: Optional[Dict] = None
        self.last_error: Optional[str] = None

    # Encode once per frame here, instead of once per connected browser.
    def publish(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._frame_cond:
            self._jpeg = buf.tobytes()
            self._seq += 1
            self._frame_cond.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 1.0):
        with self._frame_cond:
            if self._seq == last_seq:
                self._frame_cond.wait(timeout)
            return self._seq, self._jpeg

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, source: str) -> None:
        self.stop()
        self._stop = threading.Event()
        self.last_error = None
        self._thread = threading.Thread(target=self._run, args=(source,), name="pipeline", daemon=True)
        self._thread.start()

    def _run(self, source: str) -> None:
        try:
            self.last_summary = self.pipeline.process(source, stop=self._stop, on_frame=self.publish)
        except Exception as exc:  # noqa: BLE001 - surface the error in the UI
            log.exception("pipeline failed on %s", source)
            self.last_error = str(exc)

    def stop(self) -> None:
        if self.running:
            self._stop.set()
            self._thread.join(timeout=15)
