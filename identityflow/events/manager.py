"""
Visit (entry / exit) state machine.

A *visit* belongs to an identity, not to a track. One person can be covered by
several tracks over a visit (occlusion, leaving the frame for a second, a
tracker switch), so:

  * ENTRY  - the first time an identity becomes active, unless it left less than
             `reentry_cooldown_s` ago, in which case the earlier visit resumes.
  * EXIT   - emitted only after the identity has had no live track for the whole
             cooldown window; the exit time is when it was last seen, and the
             visit's dwell time is recorded.

This debouncing is what keeps "unique visitors" and "entries" honest when a face
blinks in and out of detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set


@dataclass
class Visit:
    identity_id: str
    entry_ts: float
    last_seen_ts: float
    tracks: Set[int] = field(default_factory=set)
    exit_pending_since: Optional[float] = None


@dataclass
class VisitEvent:
    kind: str                 # "entry" | "exit"
    identity_id: str
    ts: float
    track_id: Optional[int] = None
    dwell_s: Optional[float] = None
    is_new_identity: bool = False


class EventManager:
    def __init__(self, reentry_cooldown_s: float = 5.0,
                 sink: Optional[Callable[[VisitEvent], None]] = None):
        self.cooldown = reentry_cooldown_s
        self.sink = sink
        self.visits: Dict[str, Visit] = {}
        self.track_owner: Dict[int, str] = {}
        self.entries = 0
        self.exits = 0

    def _emit(self, ev: VisitEvent) -> VisitEvent:
        if ev.kind == "entry":
            self.entries += 1
        else:
            self.exits += 1
        if self.sink:
            self.sink(ev)
        return ev

    def assign(self, track_id: int, identity_id: str, ts: float, is_new: bool = False) -> Optional[VisitEvent]:
        """Bind a track to an identity. Returns the ENTRY event if a new visit started."""
        self.track_owner[track_id] = identity_id
        visit = self.visits.get(identity_id)
        if visit is not None:  # already active, or returning inside the cooldown
            visit.tracks.add(track_id)
            visit.exit_pending_since = None
            visit.last_seen_ts = ts
            return None
        self.visits[identity_id] = Visit(identity_id, ts, ts, {track_id})
        return self._emit(VisitEvent("entry", identity_id, ts, track_id, is_new_identity=is_new))

    def seen(self, track_id: int, ts: float) -> None:
        fid = self.track_owner.get(track_id)
        if fid and fid in self.visits:
            self.visits[fid].last_seen_ts = ts

    def release(self, track_id: int, ts: float) -> None:
        """Track ended (or lost its identity). Starts the exit countdown if it was the last one."""
        fid = self.track_owner.pop(track_id, None)
        if fid is None or fid not in self.visits:
            return
        v = self.visits[fid]
        v.tracks.discard(track_id)
        if not v.tracks:
            v.exit_pending_since = ts

    def tick(self, ts: float) -> List[VisitEvent]:
        out = []
        for fid in list(self.visits):
            v = self.visits[fid]
            if v.exit_pending_since is not None and ts - v.exit_pending_since >= self.cooldown:
                out.append(self._close(fid))
        return out

    def flush(self, ts: float) -> List[VisitEvent]:
        """End of stream: close every open visit."""
        return [self._close(fid) for fid in list(self.visits)]

    def _close(self, fid: str) -> VisitEvent:
        v = self.visits.pop(fid)
        for tid in list(v.tracks):
            self.track_owner.pop(tid, None)
        return self._emit(VisitEvent("exit", fid, v.last_seen_ts,
                                     dwell_s=max(0.0, v.last_seen_ts - v.entry_ts)))

    def active_identities(self) -> Set[str]:
        return {fid for fid, v in self.visits.items() if v.tracks}

    def reset(self) -> None:
        self.visits.clear()
        self.track_owner.clear()
