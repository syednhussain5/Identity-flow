"""Minimal Flask dashboard: live feed, counters, demographics, events, identities, CSV export."""

from __future__ import annotations

import csv
import datetime as dt
import io
import os
import uuid
from pathlib import Path

from flask import Flask, Response, abort, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from .controller import PipelineController

ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _serialize(row: dict) -> dict:
    return {k: (v.isoformat(timespec="seconds") if isinstance(v, dt.datetime) else v) for k, v in row.items()}


def create_app(controller: PipelineController, cfg) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3  # 2 GB uploads
    pipeline = controller.pipeline
    db = pipeline.db
    upload_dir = Path(cfg.dashboard.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    media_root = Path(cfg.events.crops_dir).resolve()

    def _media_url(path):
        if not path:
            return None
        try:
            rel = Path(path).resolve().relative_to(media_root)
        except ValueError:
            return None
        return "/media/" + rel.as_posix()

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/video_feed")
    def video_feed():
        def gen():
            seq = -1
            while True:
                seq, jpeg = controller.wait_frame(seq)
                if jpeg is None:
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/source")
    def set_source():
        """Upload a video file, or pass {"url": "rtsp://..."} / a webcam index."""
        if "video" in request.files:
            f = request.files["video"]
            name = secure_filename(f.filename or "")
            if Path(name).suffix.lower() not in ALLOWED_EXT:
                return jsonify(error=f"unsupported file type: {name}"), 400
            path = upload_dir / f"{uuid.uuid4().hex[:8]}_{name}"
            f.save(path)
            source = str(path)
        else:
            source = ((request.get_json(silent=True) or {}).get("url") or "").strip()
            if not source:
                return jsonify(error="no video or url given"), 400
        controller.start(source)
        return jsonify(status="started", source=os.path.basename(source))

    @app.post("/api/stop")
    def stop():
        controller.stop()
        return jsonify(status="stopped")

    @app.get("/api/stats")
    def stats():
        today = dt.datetime.combine(dt.date.today(), dt.time.min)
        out = db.stats(since=today)
        out["live"] = pipeline.live_state()
        out["error"] = controller.last_error
        return jsonify(out)

    @app.get("/api/events")
    def recent_events():
        limit = min(int(request.args.get("limit", 30)), 500)
        rows = []
        for r in db.recent_events(limit):
            r = _serialize(r)
            r["image_url"] = _media_url(r.pop("image_path", None))
            rows.append(r)
        return jsonify(rows)

    @app.get("/api/identities")
    def list_identities():
        limit = min(int(request.args.get("limit", 60)), 1000)
        rows = []
        for r in db.list_identities(limit):
            r = _serialize(r)
            r["thumbnail_url"] = _media_url(r.pop("thumbnail", None))
            rows.append(r)
        return jsonify(rows)

    @app.get("/api/export/events.csv")
    def export_events():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "identity_id", "event_type", "ts", "track_id", "dwell_s", "source"])
        for r in db.all_events():
            w.writerow([r["id"], r["identity_id"], r["event_type"], r["ts"], r["track_id"], r["dwell_s"], r["source"]])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=events.csv"})

    @app.get("/media/<path:rel>")
    def media(rel):
        target = (media_root / rel).resolve()
        if media_root not in target.parents or not target.is_file():  # path-traversal guard
            abort(404)
        return send_file(target, max_age=3600)

    return app
