"""
Data-retention job: delete biometric data (embeddings, events, face crops) for
visitors not seen in N days. Face embeddings are personal data - keeping them
forever is a liability, so retention is a first-class feature.

  python tools/purge_old_data.py --days 30           # dry run
  python tools/purge_old_data.py --days 30 --apply
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from sqlalchemy import func, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identityflow.config import load_config  # noqa: E402
from identityflow.storage.database import Database, identities  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--days", type=int)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    days = args.days if args.days is not None else cfg.storage.retention_days
    cutoff = dt.datetime.now() - dt.timedelta(days=days)
    db = Database(cfg.storage.url)
    with db.engine.connect() as conn:
        n = conn.execute(select(func.count()).select_from(identities)
                         .where(identities.c.last_seen < cutoff)).scalar()
    print(f"{n} identities not seen since {cutoff:%Y-%m-%d}")
    if not args.apply:
        print("Dry run - add --apply to delete.")
        return
    count, thumbs = db.purge_before(cutoff)
    for t in thumbs:
        Path(t).unlink(missing_ok=True)
    print(f"Deleted {count} identities and {len(thumbs)} thumbnails.")


if __name__ == "__main__":
    main()
