from __future__ import annotations

import logging
import os
from typing import List

import onnxruntime as ort

log = logging.getLogger(__name__)


def pick_providers(device: str = "auto") -> List[str]:
    """CUDA when available and requested, otherwise CPU."""
    available = ort.get_available_providers()
    if device.startswith("cpu"):
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_session(model_path: str, device: str = "auto") -> ort.InferenceSession:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run `python tools/download_models.py` first."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=pick_providers(device))
    log.info("ONNX session %s on %s", os.path.basename(model_path), sess.get_providers()[0])
    return sess
