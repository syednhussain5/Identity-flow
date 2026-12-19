"""
End-to-end processing loop.

    frame ─▶ [detect every N frames] ─▶ ByteTrack (Kalman) ─▶ per track:
             align (5 landmarks) ─▶ quality gate ─▶ batched ArcFace ─▶ evidence
             ─▶ dual-threshold decision vs gallery ─▶ visit events ─▶ async DB writer
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .config import AppConfig
from .events.manager import EventManager, VisitEvent
from .identity.gallery import IdentityGallery
from .identity.resolver import NEW, SWITCH, Decision, IdentityResolver
from .storage.database import Database
from .storage.writer import AsyncWriter
from .tracking.tracker import ByteTracker, Track
from .utils.metrics import StageTimer
from .video.source import VideoSource
from .vision.alignment import align_face, crop_for_attributes
from .vision.attributes import GenderAgeEstimator
from .vision.detector import Detection, FaceDetector
from .vision.embedder import ArcFaceEmbedder
from .vision.quality import assess_quality

log = logging.getLogger(__name__)

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

COLOR_KNOWN = (80, 200, 60)     # returning visitor
COLOR_NEW = (230, 160, 40)      # first-time visitor
COLOR_PENDING = (170, 170, 170) # still collecting evidence


def enhance_low_light(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def loose_crop(frame: np.ndarray, bbox, pad: float = 0.25) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    x2, y2 = int(min(w, x2 + pw)), int(min(h, y2 + ph))
    crop = frame[y1:y2, x1:x2]
    if crop.size and crop.shape[0] > 256:  # cap thumbnail size
        s = 256 / crop.shape[0]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return crop.copy()


class Pipeline:
    def __init__(self, cfg: AppConfig, db: Optional[Database] = None):
        self.cfg = cfg
        self.timer = StageTimer()
        self.db = db or Database(cfg.storage.url)
        self.writer = AsyncWriter(self.db)

        d = cfg.detection
        self.detector = FaceDetector(d.model, d.conf_low, d.input_size, d.device, d.half)
        onnx_device = "cpu" if self.detector.device == "cpu" else "cuda"
        self.embedder = ArcFaceEmbedder(cfg.recognition.model, onnx_device, cfg.recognition.batch_size)
        self.attributes = None
        if cfg.attributes.enabled:
            if Path(cfg.attributes.model).exists():
                self.attributes = GenderAgeEstimator(cfg.attributes.model, onnx_device)
            else:
                log.warning("Attribute model %s missing - demographics disabled", cfg.attributes.model)

        r = cfg.recognition
        self.gallery = IdentityGallery(self.embedder.dim, r.max_exemplars, r.exemplar_diversity)
        self.gallery.load(self.db.load_gallery())
        self.identity_meta: Dict[str, dict] = {
            row["id"]: {"gender": row["gender"], "age": row["age"]}
            for row in self.db.list_identities(limit=1_000_000)
        }
        log.info("Gallery loaded: %d identities, %d exemplars", len(self.gallery), self.gallery.num_exemplars)

        self.resolver = IdentityResolver(self.gallery, r)
        self.events = EventManager(cfg.events.reentry_cooldown_s, sink=self._on_event)
        self.source_name = ""
        self.run_stats: Dict[str, int] = {}
        self.state = {"status": "idle", "source": None, "frame": 0, "frames_total": None,
                      "in_frame": 0, "enhance": False}
        self._lock = threading.Lock()
        self.detector.warmup()

    # ── public API ───────────────────────────────────────────────────────
    def process(self, source: str, stop: Optional[threading.Event] = None,
                on_frame: Optional[Callable[[np.ndarray], None]] = None,
                max_frames: Optional[int] = None, save_video: Optional[str] = None) -> Dict:
        stop = stop or threading.Event()
        src = VideoSource(source, realtime=True if self.cfg.video.realtime else None)
        self.source_name = Path(source).name if not src.realtime else source
        tc = self.cfg.tracking
        tracker = ByteTracker(src.fps, tc.max_age_s, tc.min_hits, self.cfg.detection.conf_high,
                              tc.iou_high, tc.iou_low, tc.new_track_conf)
        self.resolver.reset()
        self.events.reset()
        self.run_stats = {"new_identities": 0, "matched": 0, "id_switches": 0, "samples": 0,
                          "rejected": 0, "tracks": 0, "unresolved_tracks": 0}
        with self._lock:
            self.state.update(status="running", source=self.source_name, frame=0,
                              frames_total=src.frame_count, in_frame=0)

        t0 = time.time()
        skip = self.cfg.detection.frame_skip
        enhance = False
        video_out = None
        n = 0
        last_ts = t0
        try:
            while not stop.is_set():
                item = src.read()
                if item is None:
                    break
                idx, frame = item
                n += 1
                ts = time.time() if src.realtime else t0 + (idx - 1) / src.fps
                last_ts = ts
                self.timer.tick_frame()
                with self.timer.stage("total"):
                    if n == 1:
                        enhance = self._decide_enhance(frame)
                    dets = None
                    if (idx - 1) % skip == 0:
                        with self.timer.stage("detect"):
                            dets = self._detect(frame, enhance)
                    with self.timer.stage("track"):
                        visible = tracker.step(dets)
                    for t in tracker.removed_last_update:
                        self._end_track(t, ts)
                    for t in visible:
                        if "start_ts" not in t.meta:
                            t.meta["start_ts"] = ts
                            self.run_stats["tracks"] += 1
                        if t.detection is not None:
                            t.meta["last_ts"] = ts
                            self.events.seen(t.track_id, ts)
                    with self.timer.stage("recognize"):
                        self._recognize(frame, visible, idx, enhance)
                    self.events.tick(ts)
                    with self._lock:
                        self.state.update(frame=idx, in_frame=len(visible), enhance=enhance)
                    if on_frame is not None or save_video:
                        with self.timer.stage("render"):
                            annotated = self._annotate(frame, visible)
                        if save_video:
                            if video_out is None:
                                h, w = annotated.shape[:2]
                                video_out = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                            src.fps, (w, h))
                            video_out.write(annotated)
                        if on_frame is not None:
                            on_frame(annotated)
                if max_frames and n >= max_frames:
                    break
        finally:
            # Close out every open track and visit so the books balance.
            for t in list(tracker.tracks):
                self._end_track(t, last_ts)
            self.events.flush(last_ts)
            src.close()
            if video_out is not None:
                video_out.release()
            self.writer.flush()
            with self._lock:
                self.state.update(status="idle", in_frame=0)

        wall = time.time() - t0
        summary = {
            "source": source,
            "frames": n,
            "wall_s": round(wall, 2),
            "processing_fps": round(n / wall, 2) if wall > 0 else 0.0,
            "unique_identities_in_gallery": len(self.gallery),
            "entries": self.events.entries,
            "exits": self.events.exits,
            **self.run_stats,
            "stages_ms": self.timer.snapshot(),
        }
        log.info("Run finished: %s", {k: v for k, v in summary.items() if k != "stages_ms"})
        return summary

    def live_state(self) -> Dict:
        with self._lock:
            s = dict(self.state)
        s["fps"] = round(self.timer.fps, 1)
        s["gallery_size"] = len(self.gallery)
        s["stages_ms"] = {k: v["ema_ms"] for k, v in self.timer.snapshot().items()}
        s["run"] = dict(self.run_stats)
        return s

    def close(self) -> None:
        self.writer.close()

    # ── stages ───────────────────────────────────────────────────────────
    def _decide_enhance(self, frame: np.ndarray) -> bool:
        mode = self.cfg.video.low_light_enhance
        if mode in ("on", True):
            return True
        if mode in ("off", False):
            return False
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
        if mean < 80:
            log.info("Low-light scene (mean luminance %.0f) - enabling CLAHE enhancement", mean)
            return True
        return False

    def _detect(self, frame: np.ndarray, enhance: bool) -> List[Detection]:
        if not enhance:
            return self.detector.detect(frame)
        h, w = frame.shape[:2]
        s = min(1.0, 1280.0 / max(h, w))
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        dets = self.detector.detect(enhance_low_light(small))
        if s < 1:
            for d in dets:
                d.bbox = d.bbox / s
                if d.landmarks is not None:
                    d.landmarks = d.landmarks / s
        return dets

    def _recognize(self, frame: np.ndarray, visible: List[Track], idx: int, enhance: bool) -> None:
        qcfg = self.cfg.quality
        jobs = []
        for t in visible:
            d = t.detection
            if d is None or d.landmarks is None:
                continue
            if not self.resolver.wants_sample(t.track_id, idx):
                continue
            aligned = align_face(frame, d.landmarks)
            if enhance:
                aligned = enhance_low_light(aligned)
            q = assess_quality(aligned, d.score, d.min_side, d.landmarks, qcfg)
            if not q.passed:
                self.resolver.note_rejection(t.track_id, q.reason, idx)
                self.run_stats["rejected"] += 1
                continue
            jobs.append((t, d, aligned, q))
        if not jobs:
            return

        with self.timer.stage("embed"):
            embs, norms = self.embedder.embed([j[2] for j in jobs])
        for (t, d, _, q), e, fn in zip(jobs, embs, norms):
            ev = self.resolver.get(t.track_id)
            better = q.score > ev.best_quality
            face_crop = attr_crop = None
            if better:
                face_crop = loose_crop(frame, d.bbox)
                if self.attributes is not None:
                    attr_crop = crop_for_attributes(frame, d.bbox)
                if enhance:  # keep thumbnails and attribute inputs consistent with what was embedded
                    face_crop = enhance_low_light(face_crop) if face_crop.size else face_crop
                    attr_crop = enhance_low_light(attr_crop) if attr_crop is not None else None
            self.resolver.add_sample(t.track_id, e, q.score, float(fn), idx,
                                     face_crop=face_crop, attr_crop=attr_crop)
            self.run_stats["samples"] += 1

        # Decide after all samples of this frame are in (cannot-link uses the current owners).
        for t, *_ in jobs:
            exclude = {self.events.track_owner[o.track_id] for o in visible
                       if o.track_id != t.track_id and o.track_id in self.events.track_owner}
            dec = self.resolver.try_decide(t.track_id, exclude)
            if dec is not None:
                self._apply(dec, t)

    def _apply(self, dec: Decision, track: Track) -> None:
        ev = self.resolver.get(dec.track_id)
        entry_ts = track.meta.get("start_ts", time.time())
        now = dt.datetime.fromtimestamp(entry_ts)
        if dec.kind == SWITCH:
            self.run_stats["id_switches"] += 1
            self.events.release(dec.track_id, track.meta.get("last_ts", entry_ts))
            track.meta["start_ts"] = track.meta.get("last_ts", entry_ts)
            return
        if dec.kind == NEW:
            fid = "v_" + uuid.uuid4().hex[:10]
            ev.identity_id = fid
            kept = self.gallery.add_identity(fid, ev.top_embeddings(self.cfg.recognition.max_exemplars))
            thumb = None
            if ev.best_face_crop is not None and ev.best_face_crop.size:
                thumb = str(Path(self.cfg.events.crops_dir) / "identities" / f"{fid}.jpg")
                self.writer.save_image(thumb, ev.best_face_crop)
            self.writer.submit(self.db.create_identity, fid, now, kept, thumb)
            meta = {"gender": None, "age": None}
            if self.attributes is not None and ev.best_attr_crop is not None:
                with self.timer.stage("attributes"):
                    gender, age = self.attributes.predict([ev.best_attr_crop])[0]
                meta = {"gender": gender, "age": age}
                self.writer.submit(self.db.set_attributes, fid, gender, age)
            self.identity_meta[fid] = meta
            self.run_stats["new_identities"] += 1
        else:
            fid = dec.identity_id
            kept = self.gallery.add_exemplars(fid, ev.top_embeddings(3))
            if len(kept):
                self.writer.submit(self.db.add_exemplars, fid, kept, now)
            self.run_stats["matched"] += 1
        self.events.assign(dec.track_id, fid, entry_ts, is_new=dec.kind == NEW)

    def _end_track(self, track: Track, ts: float) -> None:
        tid = track.track_id
        ev = self.resolver.evidence.get(tid)
        last_ts = track.meta.get("last_ts", ts)
        if ev is not None:
            if not ev.decided and ev.samples:
                exclude = self.events.active_identities() - {self.events.track_owner.get(tid)}
                dec = self.resolver.try_decide(tid, exclude, force=True)
                if dec is not None:
                    self._apply(dec, track)
                else:
                    self.run_stats["unresolved_tracks"] += 1
            elif not ev.decided:
                self.run_stats["unresolved_tracks"] += 1
            if not ev.decided:
                log.info("track #%d ended unresolved: %d good samples, rejected=%s",
                         tid, len(ev.samples), ev.rejected or "{}")
                for reason, cnt in ev.rejected.items():
                    self.run_stats[f"rejected_{reason}"] = self.run_stats.get(f"rejected_{reason}", 0) + cnt
            if ev.decided and ev.post_samples:
                # Enrich the gallery with the extra poses seen during this visit.
                kept = self.gallery.add_exemplars(ev.identity_id, ev.top_embeddings(4))
                if len(kept):
                    self.writer.submit(self.db.add_exemplars, ev.identity_id, kept,
                                       dt.datetime.fromtimestamp(last_ts))
        self.events.release(tid, last_ts)
        self.resolver.drop(tid)

    def _on_event(self, e: VisitEvent) -> None:
        ts = dt.datetime.fromtimestamp(e.ts)
        img = None
        if e.kind == "entry" and self.cfg.events.save_crops and e.track_id is not None:
            ev = self.resolver.evidence.get(e.track_id)
            if ev is not None and ev.best_face_crop is not None and ev.best_face_crop.size:
                img = str(Path(self.cfg.events.crops_dir) / ts.strftime("%Y-%m-%d")
                          / f"entry_{e.identity_id}_{ts.strftime('%H%M%S_%f')[:13]}.jpg")
                self.writer.save_image(img, ev.best_face_crop)
        self.writer.submit(self.db.log_event, e.identity_id, e.kind, ts, e.track_id,
                           None if e.dwell_s is None else round(e.dwell_s, 2), img, self.source_name)
        if e.kind == "entry":
            log.info("ENTRY %s (%s)", e.identity_id, "new" if e.is_new_identity else "returning")
        else:
            log.info("EXIT  %s dwell=%.1fs", e.identity_id, e.dwell_s or 0.0)

    # ── rendering ────────────────────────────────────────────────────────
    def _annotate(self, frame: np.ndarray, visible: List[Track]) -> np.ndarray:
        h, w = frame.shape[:2]
        s = min(1.0, self.cfg.video.max_display_width / float(w))
        img = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame.copy()
        for t in visible:
            x1, y1, x2, y2 = (t.bbox * s).astype(int)
            ev = self.resolver.evidence.get(t.track_id)
            if ev is not None and ev.decided:
                color = COLOR_NEW if ev.is_new else COLOR_KNOWN
                meta = self.identity_meta.get(ev.identity_id, {})
                label = ev.identity_id[-6:]
                if meta.get("gender"):
                    label += f" {meta['gender']}{meta.get('age', '')}"
            else:
                color = COLOR_PENDING
                label = f"#{t.track_id} {len(ev.samples) if ev else 0}/{self.cfg.recognition.min_samples}"
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        hud = (f"unique {len(self.gallery)}  |  in frame {len(visible)}  |  "
               f"entries {self.events.entries}  |  {self.timer.fps:.1f} fps")
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (20, 20, 20), -1)
        cv2.putText(img, hud, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        return img
