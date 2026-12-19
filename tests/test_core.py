"""Unit tests for the model-free parts: alignment, quality, tracking, gallery, resolver, events, storage."""

from __future__ import annotations

import datetime as dt

import cv2
import numpy as np
import pytest

from identityflow.config import QualityConfig, RecognitionConfig
from identityflow.events.manager import EventManager
from identityflow.identity.gallery import IdentityGallery
from identityflow.identity.resolver import MATCH, NEW, SWITCH, IdentityResolver
from identityflow.storage.database import Database
from identityflow.tracking.tracker import ByteTracker, iou_matrix
from identityflow.vision.alignment import ARCFACE_TEMPLATE, umeyama_similarity
from identityflow.vision.detector import Detection
from identityflow.vision.quality import assess_quality, pose_from_landmarks

rng = np.random.default_rng(42)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def noisy(base, sigma, n=1):
    return unit(base + sigma * rng.standard_normal((n, base.shape[-1])).astype(np.float32))


# ── alignment / quality ───────────────────────────────────────────────────
def test_umeyama_recovers_similarity_transform():
    ang, s, t = np.deg2rad(17), 2.3, np.array([40.0, -12.0])
    R = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    src = ARCFACE_TEMPLATE.astype(np.float64)
    dst = src @ R.T + t
    M = umeyama_similarity(src, dst)
    assert np.allclose(M[:, :2], R, atol=1e-4) and np.allclose(M[:, 2], t, atol=1e-3)


def test_pose_frontal_vs_turned():
    yaw, pitch = pose_from_landmarks(ARCFACE_TEMPLATE)
    assert abs(yaw) < 0.02 and abs(pitch) < 0.02
    turned = ARCFACE_TEMPLATE.copy()
    turned[2, 0] += 15  # nose shifted toward one eye = head turned
    assert abs(pose_from_landmarks(turned)[0]) > 0.4


def test_quality_penalises_blur():
    img = (rng.uniform(0, 255, (112, 112, 3))).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    blurred = cv2.GaussianBlur(img, (15, 15), 6)
    cfg = QualityConfig()
    sharp_q = assess_quality(img, 0.9, 100, ARCFACE_TEMPLATE, cfg)
    blur_q = assess_quality(blurred, 0.9, 100, ARCFACE_TEMPLATE, cfg)
    assert sharp_q.score > blur_q.score
    assert not blur_q.passed and blur_q.reason == "blurry"


# ── tracking ──────────────────────────────────────────────────────────────
def det(x, y, s=80, score=0.9):
    return Detection(np.array([x, y, x + s, y + s], np.float32), score, None)


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    assert np.allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)


def test_tracker_keeps_id_through_frame_skips_and_low_conf():
    trk = ByteTracker(fps=25, min_hits=2)
    ids = set()
    for f in range(60):
        x = 100 + 4 * f
        if f % 3 != 0:
            vis = trk.step(None)                      # detector skipped: Kalman prediction only
        else:
            conf = 0.3 if 30 <= f < 40 else 0.9       # face turns away: low confidence
            vis = trk.step([det(x, 200, score=conf)])
        ids |= {t.track_id for t in vis}
    assert ids == {1}


def test_tracker_two_crossing_objects_keep_ids():
    trk = ByteTracker(fps=25, min_hits=1)
    for f in range(40):
        a = det(100 + 10 * f, 100)
        b = det(500 - 10 * f, 300)  # different rows: paths cross in x but never overlap
        vis = trk.step([a, b])
    by_y = {round(float(t.bbox[1]) / 100): t.track_id for t in vis}
    assert by_y == {1: 1, 3: 2}


def test_tracker_drops_one_frame_false_positive():
    trk = ByteTracker(fps=25, min_hits=3)
    trk.step([det(100, 100)])
    for _ in range(5):
        trk.step([])
    assert trk.tracks == []


# ── gallery ───────────────────────────────────────────────────────────────
def test_gallery_search_and_diversity():
    g = IdentityGallery(dim=64, max_exemplars=4, diversity=0.9)
    a, b = unit(rng.standard_normal(64)), unit(rng.standard_normal(64))
    kept = g.add_identity("A", np.stack([a, a, noisy(a, 0.01)[0]]))
    assert len(kept) == 1                                # near-duplicates filtered
    g.add_identity("B", b[None])
    hits = g.search(noisy(a, 0.2)[0], k=2)
    assert hits[0][0] == "A" and hits[0][1] > hits[1][1]
    assert g.search(a, k=1, exclude={"A"})[0][0] == "B"  # cannot-link exclusion


def test_gallery_caps_exemplars_and_merges():
    g = IdentityGallery(dim=32, max_exemplars=3, diversity=0.99)
    a = unit(rng.standard_normal(32))
    g.add_identity("A", noisy(a, 1.0, 6))
    assert len(g.exemplars("A")) == 3
    g.add_identity("B", noisy(a, 1.0, 2))
    g.merge("B", "A")
    assert len(g) == 1 and len(g.exemplars("A")) == 3


# ── resolver ──────────────────────────────────────────────────────────────
def make_resolver(**kw):
    cfg = RecognitionConfig(match_threshold=0.5, new_threshold=0.3, min_samples=3, max_samples=6,
                            embed_interval=1, reverify_every=2, **kw)
    g = IdentityGallery(dim=128)
    return IdentityResolver(g, cfg), g


def feed(res, tid, embs, start=0):
    for i, e in enumerate(embs):
        res.add_sample(tid, e, 0.9, 25.0, start + i)


def test_resolver_waits_for_min_samples_then_new():
    res, g = make_resolver()
    person = unit(rng.standard_normal(128))
    feed(res, 1, noisy(person, 0.05, 2))
    assert res.try_decide(1, set()) is None
    feed(res, 1, noisy(person, 0.05, 1), start=2)
    assert res.try_decide(1, set()).kind == NEW


def test_resolver_matches_returning_visitor_and_respects_cannot_link():
    res, g = make_resolver()
    person = unit(rng.standard_normal(128))
    g.add_identity("P", noisy(person, 0.05, 3))
    feed(res, 7, noisy(person, 0.08, 3))
    d = res.try_decide(7, set())
    assert d.kind == MATCH and d.identity_id == "P"
    feed(res, 8, noisy(person, 0.08, 3))
    assert res.try_decide(8, exclude={"P"}).kind == NEW   # P already on screen elsewhere


def test_resolver_gray_zone_defers_then_resolves():
    res, g = make_resolver()
    a = unit(rng.standard_normal(128))
    g.add_identity("A", a[None])
    # Construct a query at cosine ~0.42 to A: inside the gray zone (0.30, 0.50).
    orth = unit(rng.standard_normal(128) - a * (a @ rng.standard_normal(128)))
    orth = unit(orth - (orth @ a) * a)
    q = unit(0.42 * a + np.sqrt(1 - 0.42 ** 2) * orth)
    feed(res, 3, np.repeat(q[None], 3, 0))
    assert res.try_decide(3, set()) is None                # undecided: collect more
    feed(res, 3, np.repeat(q[None], 3, 0), start=3)        # reaches max_samples
    assert res.try_decide(3, set()).kind == MATCH          # 0.42 >= midpoint 0.40


def test_resolver_detects_identity_switch():
    res, g = make_resolver()
    a, b = unit(rng.standard_normal(128)), unit(rng.standard_normal(128))
    g.add_identity("A", noisy(a, 0.05, 3))
    feed(res, 5, noisy(a, 0.05, 3))
    d = res.try_decide(5, set())
    res.get(5).identity_id = d.identity_id
    feed(res, 5, noisy(b, 0.05, 2), start=3)               # tracker swapped to person b
    sw = res.try_decide(5, set())
    assert sw.kind == SWITCH and sw.previous_identity == "A"
    assert not res.get(5).decided


# ── events ────────────────────────────────────────────────────────────────
def test_events_debounce_reentry_and_dwell():
    got = []
    em = EventManager(reentry_cooldown_s=5, sink=got.append)
    em.assign(1, "A", ts=0.0, is_new=True)
    em.seen(1, 10.0)
    em.release(1, 10.0)
    em.tick(12.0)                       # inside cooldown: no exit yet
    em.assign(2, "A", ts=13.0)          # same person back -> same visit, no new entry
    em.seen(2, 20.0)
    em.release(2, 20.0)
    em.tick(26.0)
    kinds = [e.kind for e in got]
    assert kinds == ["entry", "exit"]
    assert got[-1].dwell_s == pytest.approx(20.0)


# ── storage ───────────────────────────────────────────────────────────────
def test_storage_roundtrip_and_merge(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 't.db'}")
    now = dt.datetime.now()
    e = unit(rng.standard_normal((2, 512)).astype(np.float32))
    with db.engine.begin() as c:
        db.create_identity(c, "A", now, e)
        db.create_identity(c, "B", now, e[:1])
        db.log_event(c, "A", "entry", now)
        db.log_event(c, "B", "entry", now)
        db.log_event(c, "A", "exit", now + dt.timedelta(seconds=9), dwell_s=9.0)
    gal = dict(db.load_gallery())
    assert np.allclose(gal["A"], e)
    s = db.stats(since=now - dt.timedelta(days=1))
    assert s["unique_visitors_total"] == 2 and s["entries_today"] == 2 and s["avg_dwell_s"] == 9.0
    db.merge_identities("B", "A")
    assert db.stats(since=now - dt.timedelta(days=1))["unique_visitors_total"] == 1
    assert len(dict(db.load_gallery())["A"]) == 3
