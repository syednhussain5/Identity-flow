"""
Reproducible micro-benchmarks behind the README's performance numbers.

  python tools/benchmark.py --source samples/sample2.mp4 --frames 300

1. Recognition path, per face:
     legacy = InsightFace FaceAnalysis on the bbox crop (re-detects the face, then embeds; v1 approach)
     new    = 5-landmark alignment + one batched ArcFace call per frame
   (legacy is skipped if the `insightface` package isn't installed)
2. Gallery search: Python loop over identities (v1) vs one matrix product
3. Tracker update cost
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityflow.config import load_config  # noqa: E402
from identityflow.identity.gallery import IdentityGallery  # noqa: E402
from identityflow.tracking.tracker import ByteTracker  # noqa: E402
from identityflow.video.source import VideoSource  # noqa: E402
from identityflow.vision.alignment import align_face  # noqa: E402
from identityflow.vision.detector import FaceDetector  # noqa: E402
from identityflow.vision.embedder import ArcFaceEmbedder  # noqa: E402


def bench_recognition(cfg, source, frames, stride):
    d = cfg.detection
    det = FaceDetector(d.model, d.conf_low, d.input_size, d.device, d.half)
    emb = ArcFaceEmbedder(cfg.recognition.model, "cpu" if det.device == "cpu" else "cuda")
    legacy = None
    try:
        from insightface.app import FaceAnalysis
        legacy = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
        legacy.prepare(ctx_id=0 if det.device != "cpu" else -1, det_size=(160, 160))
    except Exception as exc:  # noqa: BLE001
        print("legacy path skipped:", exc)

    src = VideoSource(source, realtime=False)
    t_det, t_new, t_old = [], [], []
    faces = old_fail = 0
    n = 0
    while n < frames:
        item = src.read()
        if item is None:
            break
        idx, frame = item
        n += 1
        if idx % stride:
            continue
        t0 = time.perf_counter()
        dets = [x for x in det.detect(frame) if x.score >= d.conf_high and x.landmarks is not None]
        t_det.append(time.perf_counter() - t0)
        if not dets:
            continue
        faces += len(dets)
        t0 = time.perf_counter()
        emb.embed([align_face(frame, x.landmarks) for x in dets])
        t_new.append((time.perf_counter() - t0) / len(dets))
        if legacy is not None:
            t0 = time.perf_counter()
            for x in dets:
                x1, y1, x2, y2 = x.bbox.astype(int)
                if not legacy.get(frame[max(0, y1):y2, max(0, x1):x2]):
                    old_fail += 1
            t_old.append((time.perf_counter() - t0) / len(dets))
    src.close()
    out = {"faces": faces, "detect_ms_per_frame": round(1000 * float(np.mean(t_det)), 1),
           "new_ms_per_face": round(1000 * float(np.mean(t_new)), 1) if t_new else None}
    if t_old:
        out["legacy_ms_per_face"] = round(1000 * float(np.mean(t_old)), 1)
        out["legacy_failed_embeddings"] = f"{old_fail}/{faces} ({100 * old_fail / max(faces, 1):.1f}%)"
        out["speedup"] = round(out["legacy_ms_per_face"] / out["new_ms_per_face"], 2)
    return out


def bench_gallery(n_ids=10_000, ex_per_id=5, dim=512, queries=50):
    rng = np.random.default_rng(0)
    g = IdentityGallery(dim, max_exemplars=ex_per_id)
    data = rng.standard_normal((n_ids, ex_per_id, dim)).astype(np.float32)
    data /= np.linalg.norm(data, axis=-1, keepdims=True)
    g.load((f"id{i}", data[i]) for i in range(n_ids))
    protos = {f"id{i}": data[i, 0] for i in range(n_ids)}  # v1 kept one embedding per id
    q = data[rng.integers(0, n_ids, queries), 0]

    t0 = time.perf_counter()
    for v in q:
        best_s = -1.0
        for _fid, e in protos.items():
            s = float(np.dot(v, e) / (np.linalg.norm(v) * np.linalg.norm(e)))
            best_s = max(best_s, s)
    loop = (time.perf_counter() - t0) / queries
    t0 = time.perf_counter()
    for v in q:
        g.search(v, k=2)
    vec = (time.perf_counter() - t0) / queries
    return {"identities": n_ids, "exemplars": n_ids * ex_per_id,
            "v1_loop_ms_1_exemplar_each": round(loop * 1000, 2),
            "v2_matrix_ms_all_exemplars": round(vec * 1000, 2),
            "speedup": round(loop / vec, 1)}


def bench_tracker(n_objects=30, steps=500):
    from identityflow.vision.detector import Detection
    rng = np.random.default_rng(1)
    pos = rng.uniform(100, 1800, (n_objects, 2))
    vel = rng.uniform(-3, 3, (n_objects, 2))
    trk = ByteTracker(fps=25)
    t0 = time.perf_counter()
    for _ in range(steps):
        pos += vel
        dets = [Detection(np.r_[p - 40, p + 40].astype(np.float32), 0.9, None) for p in pos]
        trk.step(dets)
    return {"objects": n_objects, "ms_per_update": round(1000 * (time.perf_counter() - t0) / steps, 3),
            "tracks": len(trk.tracks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="samples/sample2.mp4")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--stride", type=int, default=5, help="benchmark every Nth frame")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = {"recognition": bench_recognition(cfg, args.source, args.frames, args.stride),
           "gallery_search": bench_gallery(),
           "tracker": bench_tracker()}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
