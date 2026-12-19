"""
IdentityFlow entry point.

  python run.py                                  # dashboard, upload a video from the browser
  python run.py --source samples/sample2.mp4     # dashboard + start processing immediately
  python run.py --source rtsp://cam/stream       # live camera (frames are dropped to stay real-time)
  python run.py --source in.mp4 --headless --save-video out.mp4   # batch mode, no web server
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading

from identityflow.config import load_config
from identityflow.utils.logging_setup import setup_logging


def main() -> int:
    ap = argparse.ArgumentParser(description="IdentityFlow - unique visitor counting with face re-ID")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", help="video file, RTSP/HTTP URL, or webcam index")
    ap.add_argument("--headless", action="store_true", help="process --source without the dashboard")
    ap.add_argument("--save-video", help="write the annotated video here")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--reset-db", action="store_true", help="wipe all identities/events first")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.log_level)
    log = logging.getLogger("identityflow")
    r = cfg.recognition
    log.info("Recognition: %s | match>=%.3f new<%.3f (calibration: %s)", r.model, r.match_threshold,
             r.new_threshold, cfg.calibration_file)

    from identityflow.pipeline import Pipeline
    from identityflow.storage.database import Database

    db = Database(cfg.storage.url)
    if args.reset_db:
        db.reset()
        log.warning("Database reset")
    pipeline = Pipeline(cfg, db)

    if args.headless:
        if not args.source:
            ap.error("--headless needs --source")
        stop = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        summary = pipeline.process(args.source, stop=stop, max_frames=args.max_frames,
                                   save_video=args.save_video)
        pipeline.close()
        print(json.dumps(summary, indent=2, default=str))
        return 0

    from identityflow.dashboard.app import create_app
    from identityflow.dashboard.controller import PipelineController

    controller = PipelineController(pipeline, cfg.dashboard.jpeg_quality)
    if args.source:
        controller.start(args.source)
    app = create_app(controller, cfg)
    host, port = args.host or cfg.dashboard.host, args.port or cfg.dashboard.port
    log.info("Dashboard on http://%s:%d", host, port)
    try:
        app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
    finally:
        controller.stop()
        pipeline.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
