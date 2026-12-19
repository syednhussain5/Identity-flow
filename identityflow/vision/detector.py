"""YOLOv8-face detector returning boxes, scores and 5-point landmarks in one pass."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: np.ndarray                  # (4,) x1, y1, x2, y2 float32
    score: float
    landmarks: Optional[np.ndarray]   # (5, 2) or None

    @property
    def min_side(self) -> float:
        return float(min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class FaceDetector:
    def __init__(self, model_path: str, conf_low: float = 0.2, input_size: int = 640,
                 device: str = "auto", half: bool = True):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        if self.model.task != "pose":
            log.warning("Detector %s has no keypoint head; alignment will fall back to bbox crops", model_path)
        self.conf_low = conf_low
        self.input_size = input_size
        self.device = resolve_device(device)
        self.half = half and self.device.startswith("cuda")
        log.info("FaceDetector ready | model=%s device=%s fp16=%s imgsz=%d",
                 model_path, self.device, self.half, input_size)

    def warmup(self) -> None:
        self.detect(np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8))

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Return every face above `conf_low`; the tracker decides what the scores mean."""
        kwargs = {"half": True} if self.half else {}  # only pass when needed (deprecated in newest ultralytics)
        res = self.model.predict(
            frame, conf=self.conf_low, imgsz=self.input_size, device=self.device,
            verbose=False, max_det=300, **kwargs,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = res.boxes.conf.cpu().numpy()
        kpts = None
        if res.keypoints is not None and res.keypoints.xy is not None:
            kpts = res.keypoints.xy.cpu().numpy().astype(np.float32)
        out = []
        for i in range(len(boxes)):
            lm = kpts[i] if kpts is not None and kpts.shape[1] == 5 else None
            out.append(Detection(boxes[i], float(scores[i]), lm))
        return out
