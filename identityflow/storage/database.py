"""
Persistence with SQLAlchemy Core: SQLite by default (zero setup), PostgreSQL by
setting IDENTITYFLOW_DB_URL=postgresql+psycopg2://user:pass@host/db.

Embeddings are stored as raw float32 bytes (not pickle - unpickling data from a
database is an arbitrary-code-execution risk).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sqlalchemy import (Column, DateTime, Float, ForeignKey, Index, Integer, LargeBinary,
                        MetaData, String, Table, create_engine, event, func, select, update, delete)
from sqlalchemy.engine import Engine

log = logging.getLogger(__name__)
metadata = MetaData()

identities = Table(
    "identities", metadata,
    Column("id", String(32), primary_key=True),
    Column("created_at", DateTime, nullable=False),
    Column("last_seen", DateTime, nullable=False),
    Column("visits", Integer, nullable=False, default=0),
    Column("gender", String(1)),
    Column("age", Integer),
    Column("thumbnail", String(255)),
    Column("merged_into", String(32), nullable=True),
)

exemplars = Table(
    "exemplars", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("identity_id", String(32), ForeignKey("identities.id"), nullable=False, index=True),
    Column("embedding", LargeBinary, nullable=False),
    Column("created_at", DateTime, nullable=False),
)

events = Table(
    "events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("identity_id", String(32), ForeignKey("identities.id"), nullable=False),
    Column("event_type", String(8), nullable=False),
    Column("ts", DateTime, nullable=False),
    Column("track_id", Integer),
    Column("dwell_s", Float),
    Column("image_path", String(255)),
    Column("source", String(255)),
    Index("ix_events_ts", "ts"),
    Index("ix_events_identity", "identity_id"),
)


def emb_to_bytes(e: np.ndarray) -> bytes:
    return np.asarray(e, dtype=np.float32).tobytes()


def bytes_to_emb(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).copy()


class Database:
    def __init__(self, url: str):
        if url.startswith("sqlite:///"):
            Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
            self.engine: Engine = create_engine(url, connect_args={"check_same_thread": False})

            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(conn, _):  # WAL = readers (dashboard) never block the writer
                cur = conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        else:
            self.engine = create_engine(url, pool_size=5, max_overflow=5, pool_pre_ping=True)
        metadata.create_all(self.engine)
        self.url = url

    # ── writes (called from the async writer thread) ─────────────────────
    def create_identity(self, conn, identity_id: str, ts: dt.datetime, embs: np.ndarray,
                        thumbnail: Optional[str] = None) -> None:
        conn.execute(identities.insert().values(id=identity_id, created_at=ts, last_seen=ts,
                                                visits=0, thumbnail=thumbnail))
        self.add_exemplars(conn, identity_id, embs, ts)

    def add_exemplars(self, conn, identity_id: str, embs: np.ndarray, ts: dt.datetime) -> None:
        rows = [{"identity_id": identity_id, "embedding": emb_to_bytes(e), "created_at": ts}
                for e in np.atleast_2d(embs) if e.size]
        if rows:
            conn.execute(exemplars.insert(), rows)

    def set_attributes(self, conn, identity_id: str, gender: str, age: int) -> None:
        conn.execute(update(identities).where(identities.c.id == identity_id)
                     .values(gender=gender, age=age))

    def log_event(self, conn, identity_id: str, kind: str, ts: dt.datetime, track_id=None,
                  dwell_s=None, image_path=None, source=None) -> None:
        conn.execute(events.insert().values(identity_id=identity_id, event_type=kind, ts=ts,
                                            track_id=track_id, dwell_s=dwell_s,
                                            image_path=image_path, source=source))
        if kind == "entry":
            conn.execute(update(identities).where(identities.c.id == identity_id)
                         .values(visits=identities.c.visits + 1, last_seen=ts))
        else:
            conn.execute(update(identities).where(identities.c.id == identity_id)
                         .values(last_seen=ts))

    def merge_identities(self, src: str, dst: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(exemplars).where(exemplars.c.identity_id == src).values(identity_id=dst))
            conn.execute(update(events).where(events.c.identity_id == src).values(identity_id=dst))
            src_visits = conn.execute(select(identities.c.visits).where(identities.c.id == src)).scalar() or 0
            conn.execute(update(identities).where(identities.c.id == dst)
                         .values(visits=identities.c.visits + src_visits))
            conn.execute(update(identities).where(identities.c.id == src).values(merged_into=dst, visits=0))

    def purge_before(self, cutoff: dt.datetime) -> Tuple[int, List[str]]:
        """Retention: delete identities not seen since `cutoff` (embeddings, events and all)."""
        with self.engine.begin() as conn:
            old = [r[0] for r in conn.execute(select(identities.c.id, identities.c.thumbnail)
                                              .where(identities.c.last_seen < cutoff))]
            thumbs = [r[0] for r in conn.execute(select(identities.c.thumbnail)
                                                 .where(identities.c.last_seen < cutoff)) if r[0]]
            if old:
                conn.execute(delete(events).where(events.c.identity_id.in_(old)))
                conn.execute(delete(exemplars).where(exemplars.c.identity_id.in_(old)))
                conn.execute(update(identities).where(identities.c.merged_into.in_(old)).values(merged_into=None))
                conn.execute(delete(identities).where(identities.c.id.in_(old)))
            return len(old), thumbs

    def reset(self) -> None:
        metadata.drop_all(self.engine)
        metadata.create_all(self.engine)

    # ── reads ────────────────────────────────────────────────────────────
    def load_gallery(self) -> List[Tuple[str, np.ndarray]]:
        with self.engine.connect() as conn:
            live = {r[0] for r in conn.execute(select(identities.c.id).where(identities.c.merged_into.is_(None)))}
            grouped: Dict[str, list] = {}
            for fid, blob in conn.execute(select(exemplars.c.identity_id, exemplars.c.embedding)
                                          .order_by(exemplars.c.id)):
                if fid in live:
                    grouped.setdefault(fid, []).append(bytes_to_emb(blob))
        return [(fid, np.stack(v)) for fid, v in grouped.items()]

    def stats(self, since: dt.datetime) -> Dict:
        with self.engine.connect() as conn:
            total = conn.execute(select(func.count()).select_from(identities)
                                 .where(identities.c.merged_into.is_(None))).scalar() or 0
            entries = conn.execute(select(func.count()).select_from(events)
                                   .where(events.c.event_type == "entry", events.c.ts >= since)).scalar() or 0
            exits = conn.execute(select(func.count()).select_from(events)
                                 .where(events.c.event_type == "exit", events.c.ts >= since)).scalar() or 0
            uniq = conn.execute(select(func.count(func.distinct(events.c.identity_id)))
                                .where(events.c.event_type == "entry", events.c.ts >= since)).scalar() or 0
            dwell = conn.execute(select(func.avg(events.c.dwell_s))
                                 .where(events.c.event_type == "exit", events.c.ts >= since)).scalar()
            returning = conn.execute(select(func.count()).select_from(identities)
                                     .where(identities.c.merged_into.is_(None), identities.c.visits > 1)).scalar() or 0
            genders = dict(conn.execute(select(identities.c.gender, func.count())
                                        .where(identities.c.merged_into.is_(None), identities.c.gender.isnot(None))
                                        .group_by(identities.c.gender)).all())
            live_with_age = (identities.c.merged_into.is_(None), identities.c.age.isnot(None))
            ages = [r[0] for r in conn.execute(select(identities.c.age).where(*live_with_age))]
        buckets = {"0-17": 0, "18-29": 0, "30-44": 0, "45-59": 0, "60+": 0}
        for a in ages:
            key = "0-17" if a < 18 else "18-29" if a < 30 else "30-44" if a < 45 else "45-59" if a < 60 else "60+"
            buckets[key] += 1
        return {
            "unique_visitors_total": int(total),
            "unique_visitors_today": int(uniq),
            "entries_today": int(entries),
            "exits_today": int(exits),
            "returning_visitors": int(returning),
            "avg_dwell_s": round(float(dwell), 1) if dwell is not None else None,
            "gender": {"M": int(genders.get("M", 0)), "F": int(genders.get("F", 0))},
            "age_buckets": buckets,
        }

    def recent_events(self, limit: int = 50) -> List[Dict]:
        q = select(events).order_by(events.c.ts.desc(), events.c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q)]

    def all_events(self) -> Iterable[Dict]:
        with self.engine.connect() as conn:
            for r in conn.execute(select(events).order_by(events.c.ts)):
                yield dict(r._mapping)

    def list_identities(self, limit: int = 100) -> List[Dict]:
        q = (select(identities).where(identities.c.merged_into.is_(None))
             .order_by(identities.c.last_seen.desc()).limit(limit))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(q)]

    def visit_intervals(self) -> Dict[str, List[Tuple[dt.datetime, dt.datetime]]]:
        """(entry, exit) intervals per identity - used as cannot-link constraints by de-dup."""
        out: Dict[str, List] = {}
        open_: Dict[str, dt.datetime] = {}
        for e in self.all_events():
            fid = e["identity_id"]
            if e["event_type"] == "entry":
                open_[fid] = e["ts"]
            elif fid in open_:
                out.setdefault(fid, []).append((open_.pop(fid), e["ts"]))
        return out
