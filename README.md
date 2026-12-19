# IdentityFlow

**Real-time unique-visitor counting with face re-identification, built for on-prem CCTV.**
It detects and tracks faces, decides whether each person is new or returning, logs every visit
(entry, exit, dwell time), and serves a small live dashboard. Built on YOLOv8-face, ByteTrack and ArcFace.

![dashboard](docs/dashboard.png)

---

## Results

All numbers below were measured on a **2-core CPU with no GPU** using the clips in `samples/`.
A GPU (CUDA PyTorch + `onnxruntime-gpu`) is several times faster.
Reproduce them with the commands under [Reproducing the numbers](#reproducing-the-numbers).

| What | Result |
|---|---|
| Threshold calibration (self-supervised, 23k genuine / 69k impostor pairs) | ResNet-50 ArcFace: **EER 0.28 %**, AUC 0.9999, d′ 5.7 → match ≥ 0.41 at FAR 1e-4 |
| Re-identification across sessions (return clip: mirrored, 3× lower resolution, darker, noisy) | **4 / 4 visitors re-identified, 0 duplicates** (both recognition models) |
| Hard overhead mall footage, 1,502 frames, 11 face tracks | **6 identities, 0 duplicates** (checked by eye); 5 tracks flagged *unidentifiable* (faces < 40 px or in profile) |
| Same footage with the v1 decision rule (1 frame, 1 threshold, no quality gate) | 10 identities, including a **child split into two IDs** (cos 0.41) and blurry registrations |
| Faces the v1 recogniser couldn't embed (it re-ran a second detector on each crop) | 6.0 % (21 / 350) → **0 %** (landmarks come from YOLO) |
| Throughput, CPU preset (MobileFaceNet, detect every 2nd frame) | **20 fps** on 4K · **33 fps** on 2.7K · 24 fps on 720p |
| Throughput, default (ResNet-50, detect every frame) on the same CPU | 6 fps on 4K · 15 fps on 2.7K (use a GPU for this model) |
| Per-face recognition on CPU | ResNet-50 295 ms → MobileFaceNet **17.8 ms** (EER 0.28 % → 0.60 %) |
| Gallery search, 10k identities | v1 loop 30.4 ms over 10k vectors → **6.9 ms over 50k exemplars** |
| Tracker update, 30 objects | 0.94 ms |

<p align="center"><img src="docs/demo_mall.jpg" width="49%"> <img src="docs/demo_family.jpg" width="49%"></p>

## How it works

```
decode thread ─▶ YOLOv8-face (boxes + 5 landmarks) ─▶ ByteTrack (Kalman + Hungarian, 2-stage)
   ─▶ per track: align ─▶ quality gate ─▶ batched ArcFace ─▶ accumulate evidence
   ─▶ dual-threshold decision vs multi-exemplar gallery ─▶ visit events ─▶ async DB writer
```

The main ideas, each of which fixes a specific failure of v1:

1. **Decide per track, not per frame.** A track collects 3–8 quality-gated embeddings and is
   matched as a quality-weighted template. Averaging cancels per-frame noise, so one blurry frame
   can no longer create a new visitor.
2. **Two thresholds and a reject option.** `s ≥ T_match` means returning, `s < T_new` means new,
   and anything between waits for more evidence. Once the track has `max_samples`, it is decided at
   the midpoint.
3. **Thresholds calibrated from your own footage, without labels.** The tracker supplies free labels:
   two samples from one track are the same person, and two faces on screen together are different
   people. `tools/calibrate_threshold.py` builds the genuine/impostor score distributions, then
   picks `T_match` at a target false-accept rate.
4. **Face quality assessment.** Each face is scored on size, sharpness of the aligned crop,
   yaw/pitch from the landmarks, exposure and detector confidence. Bad samples are never embedded.
   The ArcFace feature norm (a MagFace-style recognisability signal) adds weight to good ones.
5. **Proper alignment.** Umeyama similarity transform from the 5 landmarks to the ArcFace template.
   v1 fed raw box crops to a second detector instead.
6. **Cannot-link constraint.** Identities already held by other on-screen tracks are excluded
   from matching. Two people in the same frame can't be the same person.
7. **Re-verification.** After assignment, a track keeps sampling sparsely. If its recent faces stop
   matching, the tracker probably swapped people, so the track is re-resolved.
8. **Multi-exemplar gallery.** Each identity keeps up to 10 *diverse* templates (different poses and
   lighting), searched with one matrix product.
9. **Visit debouncing.** Entries and exits belong to identities, not tracks. If a person disappears
   and reappears within `reentry_cooldown_s`, the original visit continues.
10. **Offline de-duplication.** Average-linkage clustering of identity prototypes, using visit
    overlap as a cannot-link. Merges are recorded (`merged_into`), never deleted.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Full walkthrough of every file and flow: [docs/IdentityFlow_Project_Guide.pdf](docs/IdentityFlow_Project_Guide.pdf) · Talking points: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

![calibration](docs/calibration.png)

## Quick start

```bash
# Python 3.9-3.12
python -m venv .venv && .venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python tools/download_models.py                       # ArcFace R50 + gender/age (ONNX)
python tools/download_models.py --pack s              # optional: MobileFaceNet for CPU

python run.py --source samples/sample.mp4             # dashboard at http://127.0.0.1:5000
```

Or run `setup_windows.bat` once.

**NVIDIA GPU.** Install the CUDA build of PyTorch first (RTX 50-series cards need a CUDA 12.8 build:
`pip install torch --index-url https://download.pytorch.org/whl/cu128`), then
`pip uninstall onnxruntime && pip install onnxruntime-gpu`. Devices are detected automatically.

**CPU only:** `python run.py --config configs/cpu.yaml --source ...`

```bash
python run.py                                         # dashboard; upload a video or open a stream there
python run.py --source rtsp://user:pass@cam/stream     # live camera: stale frames are dropped, auto-reconnect
python run.py --source in.mp4 --headless --save-video out.mp4   # batch mode, prints a JSON summary
python run.py --reset-db                              # wipe identities and events
```

**PostgreSQL** (default is SQLite, zero setup): `pip install psycopg2-binary`, then
`set IDENTITYFLOW_DB_URL=postgresql+psycopg2://user:pass@localhost:5432/identityflow`.
Credentials live in the environment, never in the repo.

## Tools

| Command | Purpose |
|---|---|
| `python tools/calibrate_threshold.py --source a.mp4 b.mp4` | Learn thresholds from your own camera. Writes `configs/calibration.json` (loaded automatically) and a histogram plot. `--from-cache` re-tunes without re-processing |
| `python tools/dedupe_identities.py [--apply]` | Find and merge duplicate identities (dry run by default) |
| `python tools/purge_old_data.py --days 30 [--apply]` | Retention: delete embeddings, events and crops of visitors not seen in N days |
| `python tools/benchmark.py --source samples/sample2.mp4` | Recognition path, gallery search and tracker micro-benchmarks |
| `python tools/download_models.py [--pack s]` | Fetch ONNX models (no `insightface` package or C++ compiler needed) |

## Configuration

Everything lives in [`configs/default.yaml`](configs/default.yaml). The settings that matter most:

| Key | Default | Effect |
|---|---|---|
| `recognition.match_threshold` / `new_threshold` | 0.41 / 0.33 (calibrated) | Above match = returning, below new = new, between = keep sampling |
| `recognition.min_samples` / `max_samples` | 3 / 8 | Evidence needed before a decision / cap before forcing one |
| `quality.min_face_px`, `min_blur_var`, `max_yaw` | 40, 40, 0.45 | Quality gate. Lowering it counts more faces but with less reliable IDs |
| `detection.frame_skip` | 1 | Detect every N frames. The Kalman filter predicts in between |
| `tracking.max_age_s` | 1.5 | How long an occluded track survives |
| `events.reentry_cooldown_s` | 5 | Gaps shorter than this don't split a visit |
| `video.low_light_enhance` | auto | CLAHE on luminance when the scene is dark |

## Project structure

```
identityflow/
  vision/      detector.py  alignment.py  quality.py  embedder.py  attributes.py  onnx_utils.py
  tracking/    kalman.py  tracker.py
  identity/    gallery.py  resolver.py
  events/      manager.py
  storage/     database.py  writer.py
  video/       source.py
  dashboard/   app.py  controller.py  templates/  static/
  pipeline.py  config.py
tools/         calibrate_threshold.py  dedupe_identities.py  purge_old_data.py  benchmark.py  download_models.py
tests/         test_core.py   (15 tests, no models needed; run in CI)
configs/       default.yaml  cpu.yaml  calibration.json  calibration_mbf.json
docs/          ARCHITECTURE.md  INTERVIEW_GUIDE.md  IdentityFlow_Project_Guide.pdf  images
run.py
```

## Reproducing the numbers

```bash
pytest                                                              # unit tests
python tools/calibrate_threshold.py --source samples/sample.mp4 samples/sample2.mp4 --interval 2
# cross-session re-ID: first visit, then the degraded "return" clip, same database
python run.py --reset-db --headless --source samples/sample.mp4
python run.py --headless --source samples/sample_return.mp4      # expect new_identities=0, matched=4
python tools/benchmark.py --source samples/sample2.mp4 --frames 900 --stride 3
```

`samples/sample_return.mp4` was made from `sample.mp4` with
`ffmpeg -i sample.mp4 -vf "hflip,scale=1280:-2,eq=brightness=-0.18:gamma=0.75,noise=alls=8:allf=t" sample_return.mp4`.

## Limitations

- **People who never show a usable face aren't counted.** They are reported separately as
  "unidentifiable" tracks. That's a deliberate choice of precision over recall: counting them would
  register embeddings that can't be re-identified later, which inflates the count over time.
- Calibration genuine pairs come from inside one track, which is easier than "same person, different
  day". That's why `new_threshold` gets an extra safety margin.
- With a gallery of N identities, the open-set false-match rate grows roughly with N. Re-calibrate
  (lower FAR target) as the gallery grows, or shard galleries by site/day.
- Gender and age are rough estimates, unreliable for children and in low light. Use them only in aggregate.
- Single camera. Cross-camera re-ID would need shared galleries and time/topology constraints.

## Privacy and licensing

Face embeddings are biometric personal data. This project stores no raw video, keeps embeddings as
plain float32 (not pickle), has a retention job, binds the dashboard to localhost by default, and
sanitises uploads. Get consent and comply with local law (e.g. India's DPDP Act, GDPR) before any
real deployment.
The InsightFace pretrained models are for **non-commercial research use**, and Ultralytics YOLO is
**AGPL-3.0**. A commercial product needs licensed or self-trained models.

## What changed from v1

| v1 | v2 |
|---|---|
| Identity decided on the first frame, one threshold | Multi-sample templates, dual threshold with reject option, re-verification |
| Hand-picked 0.45 threshold + resolution/brightness heuristics | Thresholds calibrated from the footage itself (genuine/impostor ROC) |
| InsightFace re-detected each bbox crop (6 % failures on small faces) | 5-landmark Umeyama alignment from YOLO, batched ONNX ArcFace, no `insightface` dependency |
| Greedy IoU tracker, stale boxes on skipped frames | ByteTrack: Kalman prediction, Hungarian matching, low-confidence rescue |
| One embedding per identity, Python loop search | Up to 10 diverse exemplars per identity, vectorised search, cannot-link |
| Synchronous DB writes and image saves on the video thread | Write-behind queue, batched transactions, SQLite WAL / PostgreSQL via SQLAlchemy |
| DB password committed in `config.json`, embeddings pickled, unsanitised upload paths | Env-var secrets, raw float32 blobs, `secure_filename` + extension allow-list, path-traversal guard |
| No tests | 15 unit tests + GitHub Actions (pytest + ruff) |
