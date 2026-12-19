# Architecture

```
                 ┌────────────── video-reader thread ──────────────┐
 file / RTSP ──▶ │ decode ─▶ bounded queue (file) / latest-only (live) │
                 └──────────────────────────┬──────────────────────┘
                                            ▼
 ┌─────────────────────────────── pipeline thread ───────────────────────────────┐
 │                                                                                │
 │  YOLOv8n-face (every N frames) ──▶ boxes + scores + 5 landmarks                │
 │            │                                                                   │
 │            ▼                                                                   │
 │  ByteTrack: Kalman predict ─▶ Hungarian(IoU) on high-conf ─▶ low-conf rescue    │
 │            │                  tentative ─▶ confirmed ─▶ lost ─▶ removed          │
 │            ▼                                                                   │
 │  per track, every k frames:                                                    │
 │    Umeyama align to ArcFace template (112x112)                                 │
 │    quality gate (size, sharpness, yaw/pitch, exposure, det score)              │
 │            │                                                                   │
 │            ▼                                                                   │
 │  ArcFace ONNX, all faces of the frame in ONE batch ──▶ unit embedding + norm    │
 │            │                                                                   │
 │            ▼                                                                   │
 │  IdentityResolver (per track)                                                  │
 │    template = Σ wᵢ·eᵢ  (w = quality × feature-norm weight)                     │
 │    gallery search (matrix product, max over exemplars, cannot-link exclusion)  │
 │    s ≥ T_match → returning │ s < T_new → new │ else wait for more samples       │
 │    after decision: sparse re-verification (catches tracker ID switches)        │
 │            │                                                                   │
 │            ▼                                                                   │
 │  EventManager: visits per identity, re-entry cooldown, dwell time              │
 │                                                                                │
 └──────────────┬─────────────────────────────────────────────────┬──────────────┘
                ▼                                                 ▼
   AsyncWriter thread (batched txns,                  PipelineController
   JPEG crops) ─▶ SQLite (WAL) / PostgreSQL           (one JPEG encode per frame)
                ▲                                                 │
                └──────────── Flask dashboard (reads) ◀───────────┘
```

## Module map

| Path | Responsibility |
|---|---|
| `identityflow/vision/detector.py` | YOLOv8-face pose model → `Detection(bbox, score, landmarks)` |
| `identityflow/vision/alignment.py` | Umeyama similarity transform to the ArcFace template; attribute crops |
| `identityflow/vision/quality.py` | Face image quality assessment + landmark pose estimation |
| `identityflow/vision/embedder.py` | Batched ArcFace ONNX inference, returns unit embeddings + raw norms |
| `identityflow/vision/attributes.py` | Gender/age ONNX model |
| `identityflow/tracking/kalman.py` | Constant-velocity Kalman filter in (cx, cy, aspect, h) |
| `identityflow/tracking/tracker.py` | ByteTrack-style two-stage association |
| `identityflow/identity/gallery.py` | Multi-exemplar gallery, vectorised search, diversity-based updates |
| `identityflow/identity/resolver.py` | Evidence accumulation, dual threshold, cannot-link, re-verification |
| `identityflow/events/manager.py` | Visit state machine (entry/exit/dwell with debounce) |
| `identityflow/storage/database.py` | SQLAlchemy Core schema + queries (SQLite or PostgreSQL) |
| `identityflow/storage/writer.py` | Write-behind queue on its own thread |
| `identityflow/video/source.py` | Threaded decoder with file / realtime modes, stream reconnect |
| `identityflow/pipeline.py` | Orchestration, timing, rendering |
| `identityflow/dashboard/` | Flask app + controller |
| `tools/` | calibration, de-duplication, retention, benchmarks, model download |

## Data model

```
identities(id PK, created_at, last_seen, visits, gender, age, thumbnail, merged_into)
exemplars (id PK, identity_id FK, embedding BLOB float32[512], created_at)
events    (id PK, identity_id FK, event_type entry|exit, ts, track_id, dwell_s, image_path, source)
```

`merged_into` makes de-duplication reversible and auditable instead of deleting rows.

## Threading model

Three long-lived threads: decoder, pipeline (all inference), DB writer. Plus Flask
request threads, which only read (SQLite WAL lets readers run alongside the writer).
Inference stays on one thread on purpose: ONNX Runtime and PyTorch already use
intra-op parallelism, and the GPU serialises kernels anyway. The original thread-pool
"async embedder" added contention without throughput.

## Timestamps

For files, event time = processing start + frame_index / fps (media time), so dwell
times are correct even when the file is processed faster or slower than real time.
For live streams it is wall-clock time.
