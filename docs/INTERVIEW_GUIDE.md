# IdentityFlow: interview guide

All numbers here are reproducible from the repo (see the README).

---

## Resume bullets (pick 3–4)

- Built **IdentityFlow**, a real-time face re-identification system for on-prem CCTV visitor analytics
  (YOLOv8-face, ByteTrack, ArcFace, ONNX Runtime, Flask, SQLAlchemy). It counts unique and returning
  visitors with entry/exit/dwell analytics.
- Replaced single-frame, single-threshold matching with **quality-gated multi-frame evidence and a
  dual-threshold reject option**. On crowded overhead mall footage this removed the duplicate
  identities the old logic produced (6 correct IDs vs 10 with duplicates).
- Designed **label-free threshold calibration** that mines genuine pairs (same track) and impostor
  pairs (co-visible tracks) from raw footage. Got EER 0.28 % over 92k pairs and set the match
  threshold at FAR 1e-4.
- Achieved **100 % cross-session re-identification (4/4, 0 duplicates)** under mirroring, 3× lower
  resolution and low light, using landmark alignment, CLAHE low-light enhancement and multi-exemplar galleries.
- Hit **20–33 fps on a 2-core CPU** (MobileFaceNet preset, 17× faster per face than ResNet-50) with a
  threaded decoder, Kalman-filled frame skipping, batched inference and a write-behind DB queue.
  Added 15 unit tests and CI.

## 60-second pitch

"IdentityFlow counts unique visitors from a CCTV feed and recognises when someone comes back. The
hard part isn't detecting faces, it's **not double-counting people**. The first version decided on
the first frame it saw, with one hand-tuned threshold, so a blurry frame or a side view would turn a
returning customer into a new one. I rebuilt it so each track gathers evidence first. Only sharp,
frontal faces get embedded, they're averaged into a template, and the decision uses two thresholds
with an 'I'm not sure yet' zone in between. The thresholds aren't guessed. I calibrate them from the
camera's own footage without labels, using the tracker. Two samples from one track must be the same
person, and two faces on screen at the same time must be different people. That gives me genuine and
impostor score distributions, so I pick the threshold for a target false-match rate. On a hard mall
clip it went from 10 IDs with duplicates to 6 correct ones, and it re-identifies people across sessions
even when the return footage is darker and lower resolution. It runs faster than real time on a laptop CPU."

---

## Deep dives (likely follow-ups)

### 1. Why not just pick a better single threshold?
Per-frame similarity is noisy, and the genuine and impostor distributions overlap in the tails
(motion blur, profile views, family resemblance). Any single cut trades false merges against false
splits. Averaging k unit embeddings shrinks the noise roughly by √k, so the distributions separate.
The gray zone between `T_new` and `T_match` is a **reject option** (Chow's rule): when uncertain,
defer and collect more data. If the evidence runs out (`max_samples`), the track is decided at the
midpoint so nothing stays pending forever.

### 2. The calibration trick: where do labels come from?
- **Genuine:** samples from the same track, at least 15 frames apart, so they aren't near-duplicates.
- **Impostor:** samples from two tracks confirmed in the *same frame*. That is a physical cannot-link constraint.
- `T_match` = impostor quantile at the target FAR (1e-4 needs ≥ 30k impostor pairs for a stable
  estimate; we had 69k). `T_new` = genuine 1 % quantile minus a 0.10 margin.
- **Known bias:** within-track genuine pairs are easier than cross-day pairs (same lighting and
  clothes), so the genuine curve is optimistic. That's why `T_new` gets a margin and the gray zone exists.
  Impostor pairs are realistic, so `T_match` is trustworthy.
- Thresholds are **model-specific**. MobileFaceNet calibrates to 0.40/0.26 vs ResNet-50's 0.41/0.33,
  so each model has its own calibration file.

### 3. Open-set identification: how does the gallery size matter?
Verification FAR is per comparison. Identification compares against N identities × k exemplars and
takes the max, so the chance of *some* false match grows roughly like N·k·FAR (FPIR). A threshold
that's safe for 100 visitors isn't safe for 100k. Mitigations: a lower FAR target as the gallery
grows, cannot-link exclusion, sharding galleries by site or time window, and retention purging.

### 4. Tracking: why ByteTrack + Kalman?
- **Kalman (constant velocity in cx, cy, aspect, h):** lets the detector run every N frames, since
  boxes are predicted in between. It also bridges short occlusions.
- **Hungarian** (`linear_sum_assignment` on −IoU) gives the optimal assignment. Greedy max-IoU
  makes order-dependent mistakes when people cross.
- **Two-stage:** detections ≥ 0.5 first, then 0.2–0.5 detections are matched *only to existing
  tracks*. A face turning away drops in confidence; throwing those detections away is what
  fragments tracks.
- Tentative → confirmed after 3 hits removes one-frame false positives.

### 5. Alignment
ArcFace was trained on faces warped to fixed landmark positions. I solve the least-squares
similarity transform (rotation, uniform scale, translation) from the 5 YOLO landmarks with
**Umeyama's SVD method**, including the reflection fix (det = −1). v1 ran InsightFace's own detector
on each crop to find landmarks. On small faces that second detector failed 6 % of the time, and it
was redundant work.

### 6. Face quality
Signals: box size, Laplacian variance on the aligned 112×112 crop (the detail actually available
to the recogniser), yaw and pitch proxies from the landmarks after removing roll, exposure and detector
confidence. These combine as a weighted geometric mean, so any single bad factor pulls the score down.
I also use the **pre-normalisation ArcFace feature norm** as a weight. With margin-based losses the
norm correlates with recognisability, which is the insight behind MagFace.

### 7. Edge cases handled
- **Two people at once:** cannot-link, so identities held by other visible tracks are excluded.
- **Tracker swaps identities during an occlusion:** post-decision re-verification. If the recent
  template falls below `T_new` against the assigned identity, release it and re-resolve.
- **Person blinks out for 2 s:** the visit is debounced by `reentry_cooldown_s`, so it doesn't count as a new entry.
- **Duplicates that slip through:** the offline clustering job (average linkage, visit-overlap
  cannot-link, reversible merges).
- **Dark scenes:** auto CLAHE on luminance, applied to the detector input (at ≤1280 px to keep it
  cheap) and to the 112 px aligned crops.

### 8. Systems and efficiency
- **Decoder thread + bounded queue:** decoding 4K H.264 overlaps with inference. In live mode only
  the newest frame is kept, so latency can't build up. RTSP auto-reconnects.
- **Batched inference:** every face that needs an embedding in a frame goes through one ONNX call.
- **Embed sparingly:** once per `embed_interval` frames per track, only while undecided, then sparse
  verification. Most frames cost only detection and tracking.
- **Write-behind DB queue:** the video thread never waits on I/O. Batched transactions, and per-row
  retry if a batch fails. SQLite WAL lets the dashboard read while the pipeline writes.
- **One JPEG encode per frame**, shared by every dashboard viewer, after downscaling to 1280 px.
- **Media time for files:** timestamps come from frame_index / fps, so dwell times are correct even
  when processing is faster or slower than real time.
- Inference stays on one thread on purpose. ORT and PyTorch already parallelise internally, so a
  thread pool around them (as in v1) only adds contention.

### 9. Accuracy/speed trade-off
| Recogniser | CPU ms/face | EER (our data) | d′ |
|---|---|---|---|
| ResNet-50 (w600k_r50) | ~295 | 0.28 % | 5.7 |
| MobileFaceNet (w600k_mbf) | 17.8 | 0.60 % | 4.9 |
On GPU, use R50 with FP16. On CPU-only edge boxes, use MobileFaceNet plus frame_skip 2.

### 10. Privacy
Embeddings are biometric data: there's a retention job, no raw video is stored, embeddings are raw
float32 (pickle from a DB is a code-execution risk), secrets live in env vars, and the dashboard binds
to localhost by default. Demographics are shown only in aggregate and labelled as estimates.

---

## Questions to expect

**How do you know it's accurate without ground truth?** Three ways. (1) Calibration ROC from
self-supervised pairs (EER 0.28 %). (2) A controlled re-ID test: the same people under degraded
conditions must map back to the same IDs (4/4). (3) Visual audit of every registered identity on the
hard clip (6 distinct people, no duplicates). Next step: hand-label a few minutes of footage and
report IDF1 and count error.

**What's your false-merge vs false-split policy?** A false merge (two people get one ID) undercounts
and corrupts the gallery permanently. A false split (one person gets two IDs) overcounts but can be
fixed later by dedupe. So `T_match` is strict (FAR 1e-4), and the system defers when uncertain.

**Why are some faces "unidentifiable"?** Faces under 40 px, heavily blurred or in profile give
embeddings that won't match on a later visit. Registering them would inflate the unique count over
time. They're reported separately, so the business still sees footfall.

**Scaling to 50 cameras?** Run detection with DeepStream or TensorRT, batched across streams.
Recognition becomes a separate service with a vector index (FAISS IVF-PQ or HNSW) instead of a NumPy
matrix. Postgres for events. Per-site galleries. Cross-camera matching gated by time and camera topology.

**What would you improve next?**
1. TensorRT FP16 engines for both models
2. a FAISS/HNSW index once the gallery passes ~100k exemplars
3. a labelled evaluation set with IDF1/MOTA
4. a passive anti-spoofing model (photo or screen attacks)
5. cross-camera re-ID
6. active learning, where gray-zone decisions are queued for human review

**What was the hardest bug?** v1 debounced duplicate entries with a 3-second wall-clock window
measured from when a person was *first identified*, not from when they left. So whenever a track
fragmented more than 3 s into a visit (an occlusion, a head turn), the same person got an extra
exit + entry pair. On top of that, `visit_count` was incremented on every recognition, not every
visit. The fix was modelling visits as a per-identity state machine: an exit only becomes final
after the identity has had no live track for the whole cooldown, measured in media time.

---

## Numbers to remember

- EER **0.28 %**, d′ **5.7**, 23k genuine / 69k impostor pairs, thresholds **0.41 / 0.33**
- Mall clip: **6 vs 10 IDs** (v1 split a child into two at cos 0.41, just under its 0.45 threshold)
- Re-ID: **4/4** across mirror + 3× downscale + low light
- v1 embedding failures on small faces **6 %** → 0 %
- CPU: **20–33 fps** (MobileFaceNet), **17.8 vs 295 ms/face**
- Gallery: **6.9 ms** for 50k exemplars vs 30 ms for v1's loop over 10k
