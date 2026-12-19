from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(level: str = "INFO", log_file: str = "data/logs/identityflow.log") -> logging.Logger:
    """Console + size-rotated file logging. Idempotent."""
    root = logging.getLogger()
    if getattr(root, "_identityflow_configured", False):
        return root
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    # Third-party libraries are chatty at INFO.
    for noisy in ("ultralytics", "werkzeug", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._identityflow_configured = True  # type: ignore[attr-defined]
    return root
