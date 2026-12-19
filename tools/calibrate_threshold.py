"""
Self-supervised threshold calibration on your own camera footage - no labels needed.

The tracker gives us free supervision:
  * GENUINE pairs  - two samples from the same track (same person), taken far apart in time
  * IMPOSTOR pairs - samples from two tracks visible in the same frame
                     (two faces on screen at once cannot be the same person)

From these we measure the score the resolver actually thresholds - a track template
(quality-weighted mean) vs. the best-matching single exemplar of another sample set -
and choose:
  match_threshold = impostor score at the target false-accept rate (+ margin)
  new_threshold   = low tail of the genuine scores (- margin for cross-visit drift)

Caveat worth knowing (and saying in an interview): within-track genuine pairs are easier
than "same person, different day" pairs, so the genuine curve is optimistic - that is why
the new_threshold gets an extra safety margin. Impostor pairs are realistic.

Usage:
  python tools/calibrate_threshold.py --source samples/sample2.mp4 --plot docs/calibration.png
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityflow.config import load_config  # noqa: E402
from identityflow.tracking.tracker import ByteTracker  # noqa: E402
from identityflow.video.source import VideoSource  # noqa: E402
from identityflow.vision.alignment import align_face  # noqa: E402
from identityflow.vision.detector import FaceDetector  # noqa: E402
from identityflow.vision.embedder import ArcFaceEmbedder  # noqa: E402
from identityflow.vision.quality import assess_quality  # noqa: E402


def collect(cfg, sources, max_frames, interval):
    d = cfg.detection
    det = FaceDetector(d.model, d.conf_low, d.input_size, d.device, d.half)
    emb = ArcFaceEmbedder(cfg.recognition.model, "cpu" if det.device == "cpu" else "cuda")
    samples = defaultdict(list)          # (source, track) -> [(frame, emb, quality)]
    cooccur = set()                      # {((src,a),(src,b))}
    for si, source in enumerate(sources):
        src = VideoSource(source, realtime=False)
        tc = cfg.tracking
        trk = ByteTracker(src.fps, tc.max_age_s, tc.min_hits, d.conf_high, tc.iou_high, tc.iou_low, tc.new_track_conf)
        last = {}
        n = 0
        while True:
            item = src.read()
            if item is None:
                break
            idx, frame = item
            n += 1
            visible = trk.step(det.detect(frame) if (idx - 1) % d.frame_skip == 0 else None)
            ids = [(si, t.track_id) for t in visible if t.detection is not None]
            for a, b in itertools.combinations(sorted(ids), 2):
                cooccur.add((a, b))
            jobs = []
            for t in visible:
                key = (si, t.track_id)
                dd = t.detection
                if dd is None or dd.landmarks is None or idx - last.get(key, -10 ** 9) < interval:
                    continue
                al = align_face(frame, dd.landmarks)
                q = assess_quality(al, dd.score, dd.min_side, dd.landmarks, cfg.quality)
                if q.passed:
                    jobs.append((key, al, q.score))
                    last[key] = idx
            if jobs:
                e, _ = emb.embed([j[1] for j in jobs])
                for (key, _, qs), v in zip(jobs, e):
                    samples[key].append((idx, v, qs))
            if n % 200 == 0:
                print(f"  {source}: frame {idx}, tracks with samples={len(samples)}", flush=True)
            if max_frames and n >= max_frames:
                break
        src.close()
    return samples, cooccur


def template(items):
    w = np.array([q for _, _, q in items], np.float32)
    e = np.stack([v for _, v, _ in items])
    t = (w[:, None] * e).sum(0)
    return t / np.linalg.norm(t)


def build_scores(samples, cooccur, min_gap, k):
    keys = [k_ for k_, v in samples.items() if len(v) >= 2]
    gen_single, imp_single, gen_tmpl, imp_tmpl = [], [], [], []
    for key in keys:
        s = samples[key]
        for (fa, ea, _), (fb, eb, _) in itertools.combinations(s, 2):
            if abs(fa - fb) >= min_gap:
                gen_single.append(float(ea @ eb))
        if len(s) >= 2 * min(k, len(s) // 2) and len(s) >= 4:
            half = len(s) // 2
            t = template(s[:min(k, half)])
            gen_tmpl.append(float(max(v @ t for _, v, _ in s[half:])))
    for a, b in cooccur:
        if a not in samples or b not in samples:
            continue
        sa, sb = samples[a], samples[b]
        for (_, ea, _), (_, eb, _) in itertools.product(sa, sb):
            imp_single.append(float(ea @ eb))
        imp_tmpl.append(float(max(v @ template(sa[:k]) for _, v, _ in sb)))
        imp_tmpl.append(float(max(v @ template(sb[:k]) for _, v, _ in sa)))
    return [np.array(x, np.float32) for x in (gen_single, imp_single, gen_tmpl, imp_tmpl)]


def roc_stats(gen, imp):
    if len(gen) == 0 or len(imp) == 0:
        return {}
    thr = np.linspace(-0.2, 1.0, 1201)
    far = np.array([(imp >= t).mean() for t in thr])
    frr = np.array([(gen < t).mean() for t in thr])
    i = int(np.argmin(np.abs(far - frr)))
    # AUC via the Mann-Whitney U statistic
    ranks = np.argsort(np.argsort(np.r_[gen, imp])) + 1
    auc = (ranks[: len(gen)].sum() - len(gen) * (len(gen) + 1) / 2) / (len(gen) * len(imp))
    dprime = (gen.mean() - imp.mean()) / np.sqrt(0.5 * (gen.var() + imp.var()) + 1e-9)
    return {"eer": round(float((far[i] + frr[i]) / 2), 4), "eer_threshold": round(float(thr[i]), 3),
            "auc": round(float(auc), 4), "d_prime": round(float(dprime), 2),
            "genuine_mean": round(float(gen.mean()), 3), "impostor_mean": round(float(imp.mean()), 3),
            "n_genuine": int(len(gen)), "n_impostor": int(len(imp))}


def recommend(gen_t, imp_t, gen_s, imp_s, target_far, frr_q, margin_match=0.02, margin_new=0.10):
    """
    match_threshold: impostor score at the target per-comparison FAR. Estimated on the large
    single-sample impostor set (tens of thousands of pairs) - template-level impostor pairs are
    too few for a tail quantile.
    new_threshold: low tail of genuine template scores, minus a margin for cross-visit drift.
    """
    imp = imp_s if len(imp_s) else imp_t
    if len(imp) >= int(3 / target_far):
        imp_q = float(np.quantile(imp, 1 - target_far))
        basis = f"empirical impostor quantile @FAR={target_far:g} over {len(imp)} pairs"
    else:
        imp_q = float(imp.max()) if len(imp) else 0.40
        basis = f"max impostor score ({len(imp)} pairs, too few for FAR={target_far:g})"
    match = float(np.clip(imp_q + margin_match, 0.30, 0.70))
    gen = gen_t if len(gen_t) >= 20 else gen_s
    gen_q = float(np.quantile(gen, frr_q)) if len(gen) else match - 0.15
    new = float(np.clip(min(gen_q - margin_new, match - 0.05), 0.15, match - 0.05))
    return {"match_threshold": round(match, 3), "new_threshold": round(new, 3), "basis": basis,
            "impostor_q": round(imp_q, 3), "genuine_low_q": round(gen_q, 3),
            "far_at_match": float((imp >= match).mean()) if len(imp) else None,
            "frr_at_match_template": float((gen_t < match).mean()) if len(gen_t) else None}


def plot(path, gen_s, imp_s, gen_t, imp_t, rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    bins = np.linspace(-0.3, 1.0, 66)
    for ax, g, i, title in ((axes[0], gen_s, imp_s, "single sample vs single sample"),
                            (axes[1], gen_t, imp_t, "track template vs best exemplar (what we threshold)")):
        ax.hist(i, bins=bins, alpha=.6, density=True, label=f"impostor (n={len(i)})", color="#d9822b")
        ax.hist(g, bins=bins, alpha=.6, density=True, label=f"genuine (n={len(g)})", color="#2f6fde")
        ax.axvline(rec["match_threshold"], color="k", ls="--", lw=1, label="match thr")
        ax.axvline(rec["new_threshold"], color="k", ls=":", lw=1, label="new thr")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("cosine similarity")
        ax.legend(fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs="+")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--interval", type=int, default=3, help="frames between samples of a track")
    ap.add_argument("--min-gap", type=int, default=15, help="min frame gap for genuine pairs")
    ap.add_argument("--target-far", type=float, default=1e-4)
    ap.add_argument("--cache", default="data/calibration_scores.npz",
                    help="score cache; re-run with --from-cache to re-tune without re-processing video")
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--frr-quantile", type=float, default=0.01)
    ap.add_argument("--out", default="configs/calibration.json")
    ap.add_argument("--plot", default="docs/calibration.png")
    ap.add_argument("--dry-run", action="store_true", help="print, don't write the calibration file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.from_cache:
        z = np.load(args.cache, allow_pickle=False)
        gen_s, imp_s, gen_t, imp_t = z["gen_s"], z["imp_s"], z["gen_t"], z["imp_t"]
        n_tracks, n_co, sources = int(z["n_tracks"]), int(z["n_co"]), [str(x) for x in z["sources"]]
    else:
        if not args.source:
            ap.error("--source is required unless --from-cache")
        print("Collecting samples ...")
        samples, cooccur = collect(cfg, args.source, args.max_frames, args.interval)
        gen_s, imp_s, gen_t, imp_t = build_scores(samples, cooccur, args.min_gap, cfg.recognition.min_samples)
        n_tracks, n_co, sources = len(samples), len(cooccur), [os.path.basename(s) for s in args.source]
        Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, gen_s=gen_s, imp_s=imp_s, gen_t=gen_t, imp_t=imp_t,
                            n_tracks=n_tracks, n_co=n_co, sources=np.array(sources))
    rec = recommend(gen_t, imp_t, gen_s, imp_s, args.target_far, args.frr_quantile)
    result = {
        "sources": sources,
        "tracks_with_samples": n_tracks,
        "cooccurring_track_pairs": n_co,
        "single_sample": roc_stats(gen_s, imp_s),
        "template": roc_stats(gen_t, imp_t),
        "recommended": rec,
        "previous": {"match_threshold": cfg.recognition.match_threshold,
                     "new_threshold": cfg.recognition.new_threshold},
    }
    print(json.dumps(result, indent=2))
    if args.plot:
        plot(args.plot, gen_s, imp_s, gen_t, imp_t, rec)
        print(f"plot -> {args.plot}")
    if not args.dry_run:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        print(f"calibration -> {args.out} (picked up automatically on next run)")


if __name__ == "__main__":
    main()
