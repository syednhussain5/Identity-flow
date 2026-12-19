"""Age / gender estimation (InsightFace genderage.onnx) for aggregate visitor demographics."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .onnx_utils import create_session


class GenderAgeEstimator:
    def __init__(self, model_path: str, device: str = "auto"):
        self.session = create_session(model_path, device)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, crops_96: List[np.ndarray]) -> List[Tuple[str, int]]:
        """crops_96: BGR crops from alignment.crop_for_attributes. Returns [(gender, age)]."""
        if not crops_96:
            return []
        blob = cv2.dnn.blobFromImages(crops_96, 1.0, (96, 96), (0, 0, 0), swapRB=True)
        pred = self.session.run([self.output_name], {self.input_name: blob})[0]
        out = []
        for p in pred:
            gender = "M" if int(np.argmax(p[:2])) == 1 else "F"
            out.append((gender, int(round(float(p[2]) * 100))))
        return out
