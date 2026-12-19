"""
Typed configuration.

Defaults live in the dataclasses below, `configs/default.yaml` overrides them,
an optional calibration file overrides the recognition thresholds, and a few
environment variables override everything (so secrets never sit in git).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

log = logging.getLogger(__name__)


@dataclass
class DetectionConfig:
    model: str = "models/yolov8n-face.pt"
    conf_high: float = 0.50          # detections above this start/extend tracks
    conf_low: float = 0.20           # second-stage (ByteTrack) association only
    input_size: int = 640
    frame_skip: int = 1              # run the detector every N frames; Kalman fills the gaps
    device: str = "auto"             # auto | cpu | cuda:0
    half: bool = True                # FP16 on CUDA


@dataclass
class QualityConfig:
    min_face_px: int = 40            # shorter bbox side
    min_blur_var: float = 40.0       # Laplacian variance on the aligned 112x112 crop
    max_yaw: float = 0.45            # normalised landmark yaw proxy (0 = frontal)
    max_pitch: float = 0.35
    min_score: float = 0.45          # combined quality score in [0, 1]


@dataclass
class RecognitionConfig:
    model: str = "models/w600k_r50.onnx"
    match_threshold: float = 0.42    # >= : same person (calibrated, see tools/calibrate_threshold.py)
    new_threshold: float = 0.28      # <  : definitely a new person; in between = keep collecting evidence
    min_samples: int = 3             # good-quality embeddings needed before a decision
    max_samples: int = 8             # stop sampling a track after this many
    embed_interval: int = 3          # frames between embedding samples of the same track
    max_exemplars: int = 10          # gallery templates kept per identity
    exemplar_diversity: float = 0.85 # only add a template if it is this dissimilar to existing ones
    reverify_every: int = 4          # re-check identity after N extra samples (catches tracker ID switches)
    batch_size: int = 16


@dataclass
class AttributesConfig:
    enabled: bool = True
    model: str = "models/genderage.onnx"


@dataclass
class TrackingConfig:
    max_age_s: float = 1.5           # keep a lost track alive this long (handles occlusion)
    min_hits: int = 3                # detections before a track is confirmed
    iou_high: float = 0.30           # min IoU to match a confident detection to a track
    iou_low: float = 0.50            # min IoU for low-confidence (2nd-stage) matches
    new_track_conf: float = 0.60


@dataclass
class EventsConfig:
    reentry_cooldown_s: float = 5.0  # an identity that re-appears within this window is the same visit
    save_crops: bool = True
    crops_dir: str = "data/crops"


@dataclass
class StorageConfig:
    url: str = "sqlite:///data/identityflow.db"
    retention_days: int = 30


@dataclass
class VideoConfig:
    source: Optional[str] = None
    realtime: bool = False           # drop stale frames (use for RTSP / webcams)
    low_light_enhance: str = "auto"  # auto | on | off  (CLAHE on luminance)
    max_display_width: int = 1280


@dataclass
class DashboardConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 5000
    upload_dir: str = "data/uploads"
    jpeg_quality: int = 75


@dataclass
class AppConfig:
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    attributes: AttributesConfig = field(default_factory=AttributesConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    calibration_file: str = "configs/calibration.json"
    log_level: str = "INFO"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge(dc: Any, data: Dict[str, Any]) -> None:
    """Recursively copy known keys from `data` into dataclass `dc` (unknown keys warn)."""
    names = {f.name: f for f in fields(dc)}
    for key, value in (data or {}).items():
        if key not in names:
            log.warning("Unknown config key ignored: %s", key)
            continue
        current = getattr(dc, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(dc, key, value)


def load_config(path: Optional[str] = "configs/default.yaml") -> AppConfig:
    cfg = AppConfig()
    if path and Path(path).exists():
        with open(path, "r", encoding="utf-8") as fh:
            _merge(cfg, yaml.safe_load(fh) or {})

    # Thresholds learned by tools/calibrate_threshold.py take precedence over the YAML.
    calib = Path(cfg.calibration_file)
    if calib.exists():
        try:
            data = json.loads(calib.read_text(encoding="utf-8"))
            rec = data.get("recommended", {})
            if "match_threshold" in rec and "new_threshold" in rec:
                cfg.recognition.match_threshold = float(rec["match_threshold"])
                cfg.recognition.new_threshold = float(rec["new_threshold"])
                log.info("Loaded calibrated thresholds from %s: match=%.3f new=%.3f",
                         calib, cfg.recognition.match_threshold, cfg.recognition.new_threshold)
        except (ValueError, OSError) as exc:
            log.warning("Could not read calibration file %s: %s", calib, exc)

    # Secrets / deployment overrides
    if os.getenv("IDENTITYFLOW_DB_URL"):
        cfg.storage.url = os.environ["IDENTITYFLOW_DB_URL"]
    if os.getenv("IDENTITYFLOW_DEVICE"):
        cfg.detection.device = os.environ["IDENTITYFLOW_DEVICE"]

    _validate(cfg)
    return cfg


def _validate(cfg: AppConfig) -> None:
    r = cfg.recognition
    if not (-1.0 <= r.new_threshold <= r.match_threshold <= 1.0):
        raise ValueError("recognition: need -1 <= new_threshold <= match_threshold <= 1")
    if r.min_samples < 1 or r.max_samples < r.min_samples:
        raise ValueError("recognition: need 1 <= min_samples <= max_samples")
    d = cfg.detection
    if not (0 < d.conf_low <= d.conf_high < 1):
        raise ValueError("detection: need 0 < conf_low <= conf_high < 1")
    if d.frame_skip < 1:
        raise ValueError("detection.frame_skip must be >= 1")
