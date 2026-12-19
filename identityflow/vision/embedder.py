"""
ArcFace embedding extraction on aligned 112x112 crops, batched through ONNX Runtime.

The original version ran InsightFace's full FaceAnalysis (a second face *detector*
plus the recognizer) on every bbox crop. Since YOLO already gives landmarks,
we skip that second detector entirely and send all faces of a frame through the
recognizer in one batched call.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .onnx_utils import create_session


class ArcFaceEmbedder:
    def __init__(self, model_path: str, device: str = "auto", batch_size: int = 16):
        self.session = create_session(model_path, device)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 112
        self.batch_size = batch_size
        self.dim = int(self.session.get_outputs()[0].shape[1])

    def embed(self, aligned: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (unit_embeddings [N, D] float32, raw_norms [N]).

        The pre-normalisation feature norm is kept because, for margin-based losses
        like ArcFace, it correlates with how recognisable the face is (the idea
        behind MagFace) - we use it as an extra quality weight.
        """
        if not aligned:
            return np.zeros((0, self.dim), np.float32), np.zeros((0,), np.float32)
        feats = []
        for i in range(0, len(aligned), self.batch_size):
            chunk = aligned[i:i + self.batch_size]
            blob = cv2.dnn.blobFromImages(chunk, 1.0 / 127.5, (self.size, self.size),
                                          (127.5, 127.5, 127.5), swapRB=True)
            feats.append(self.session.run([self.output_name], {self.input_name: blob})[0])
        f = np.concatenate(feats, axis=0).astype(np.float32)
        norms = np.linalg.norm(f, axis=1)
        return f / np.maximum(norms[:, None], 1e-6), norms
