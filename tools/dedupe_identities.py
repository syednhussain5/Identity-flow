"""
Offline identity de-duplication (run nightly, or whenever the count looks inflated).

Online decisions are made with partial information; some duplicates slip through
(e.g. a person first seen only in profile). This job revisits the whole gallery:

  1. one prototype per identity = mean of its exemplars (re-normalised)
  2. average-linkage agglomerative clustering on cosine distance
  3. cannot-link: identities whose visits overlapped in time were on screen together,
     so they are never merged even if they look alike (twins, look-alikes)
  4. each cluster is folded into its oldest identity (events and exemplars re-pointed)

Dry-run by default; pass --apply to write.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityflow.config import load_config  # noqa: E402
from identityflow.storage.database import Database  # noqa: E402


def overlapping(a, b) -> bool:
    return any(s1 <= e2 and s2 <= e1 for s1, e1 in a for s2, e2 in b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--threshold", type=float, help="merge if cluster similarity >= this "
                                                    "(default: recognition.match_threshold + 0.05)")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    thr = args.threshold if args.threshold is not None else cfg.recognition.match_threshold + 0.05
    db = Database(cfg.storage.url)
    gallery = db.load_gallery()
    if len(gallery) < 2:
        print("Fewer than two identities - nothing to do.")
        return
    ids = [fid for fid, _ in gallery]
    protos = np.stack([(e.mean(0) / np.linalg.norm(e.mean(0))) for _, e in gallery])
    dist = np.clip(1.0 - protos @ protos.T, 0, 2)

    intervals = db.visit_intervals()
    for i, j in zip(*np.triu_indices(len(ids), 1)):
        if overlapping(intervals.get(ids[i], []), intervals.get(ids[j], [])):
            dist[i, j] = dist[j, i] = 2.0  # cannot-link
    np.fill_diagonal(dist, 0)

    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1.0 - thr, criterion="distance")

    created = {r["id"]: r["created_at"] for r in db.list_identities(limit=10 ** 7)}
    merges = []
    for lab in np.unique(labels):
        members = [ids[i] for i in np.flatnonzero(labels == lab)]
        if len(members) < 2:
            continue
        keep = min(members, key=lambda m: created.get(m))
        for m in members:
            if m != keep:
                sim = float(protos[ids.index(m)] @ protos[ids.index(keep)])
                merges.append((m, keep, sim))

    print(f"{len(ids)} identities, merge threshold {thr:.3f}: {len(merges)} merge(s) proposed")
    for src, dst, sim in merges:
        print(f"  {src} -> {dst}  (prototype similarity {sim:.3f})")
    if args.apply:
        for src, dst, _ in merges:
            db.merge_identities(src, dst)
        print(f"Applied. Unique visitors now: {len(ids) - len(merges)}")
    elif merges:
        print("Dry run - re-run with --apply to merge.")


if __name__ == "__main__":
    main()
