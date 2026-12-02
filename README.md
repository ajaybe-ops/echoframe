# ECHOFRAME

[![ci](https://github.com/ajaybe-ops/echoframe/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/echoframe/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab)](https://www.python.org/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Visual version control for a physical desk.** A single fixed webcam becomes a queryable history of object states: what appeared, what disappeared, what moved, when, and with visual evidence.

ECHOFRAME is not a detector demo. Every output is a **state change relative to a prior snapshot**.

```
webcam ──► YOLO11 ──► ByteTrack ──► SAM 2 ──► DINOv2
                                                  │
                                          snapshot (SQLite + frames + masks)
                                                  │
                     ORB + RANSAC homography ──► diff engine
                                                  │
                              added / removed / moved + evidence
                                                  │
                                  FastAPI ──► Streamlit dashboard
                                      └─────► rule-based NL query
```

## What works

- **Added / removed / moved** classification with one-to-one Hungarian assignment and two independent gates: warped-bbox IoU `>= 0.30` **and** DINOv2 cosine `>= 0.85`.
- **Lighting-robust** comparison: ORB + RANSAC aligns B into A, DINOv2 decides object identity. No raw-pixel differencing anywhere.
- **SQLite history** with snapshots, objects, masks, embeddings, homographies, changes and timestamps.
- **Evidence for every change**: annotated JPEG (green added, red removed, yellow moved, arrow for moves) stored under `data/evidence/`.
- **Labeled benchmark**: 22 scene pairs, real YOLO11n boxes + real DINOv2 ViT-S/14 embeddings pinned per pair, per-class precision/recall/F1/FPR, generated [`docs/metrics.md`](docs/metrics.md).
- **API**: `/snapshot`, `/diff`, `/timeline`, `/query`, `/evidence/{id}`, `/snapshot/{id}`, `/health`.
- **Streamlit dashboard**: timeline scrubber, side-by-side diff, evidence gallery, NL query box.
- **Object memory**: last-known normalized position per tracked object ID.
- **No training, no fine-tuning, no LLM, no 3D reconstruction.**

## Quickstart

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/<your-user>/echoframe.git
cd echoframe
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

> **PyTorch blocked?** ECHOFRAME ships pretrained ONNX exports (`models/yolo11n.onnx`, `models/dinov2-small.onnx`) and automatically uses them if PyTorch/Ultralytics cannot load. Both are still the real pretrained YOLO11n and DINOv2 ViT-S/14 weights. No model is trained here.

### 1. Run the metrics (one command)

```bash
make eval
# or: python -m pytest tests/test_metrics.py -q
```

This writes [`docs/metrics.md`](docs/metrics.md) and fails if precision `< 0.75`, recall `< 0.70`, or FPR `> 0.20`.

**Measured on the committed 22-pair set:**

| Metric | Result | Gate |
|---|---:|---:|
| Precision | **0.953** | >= 0.75 |
| Recall | **0.976** | >= 0.70 |
| F1 | **0.965** | — |
| False-positive rate | **0.034** | <= 0.20 |

41 true positives, 2 false positives, 1 false negative, 57 unchanged-object negatives. Added and removed are both 1.000 precision/recall; moved is 0.867 / 0.929.

### 2. Run a real diff with evidence

```bash
make demo
# or: python scripts/demo.py --reset
```

The demo replays a labeled pair's pinned YOLO11/DINOv2 artifacts (deterministic, matches the metrics), stores two snapshots, computes a diff, writes evidence, and answers a query. Add `--live` to run YOLO11 → ByteTrack → SAM 2 → DINOv2 on the same frames instead.

### 3. Start the UI

```bash
uvicorn api.main:app --reload          # terminal 1
streamlit run dashboard/app.py         # terminal 2
```

Open the Streamlit URL. Capture from a webcam with the sidebar button, or upload a frame:

```bash
curl -X POST http://127.0.0.1:8000/snapshot \
  -F "file=@data/labeled_pairs/pair_00/a.jpg"
```

## CLI

```bash
python scripts/echoframe.py snapshot --frame path/to/frame.jpg   # or no --frame for webcam
python scripts/echoframe.py timeline
python scripts/echoframe.py diff --from 1 --to 2
python scripts/echoframe.py query "did the laptop move in the last 30 minutes"
```

## Algorithm

### 1. Alignment

`spatial/alignment.py` detects ORB features on CLAHE-equalized grayscale frames, applies a Lowe ratio test, and estimates `H: B -> A` with RANSAC. The matrix is validated (finite, non-degenerate, plausible warped area) before use; otherwise the diff logs a warning and falls back to identity. B's bounding boxes are warped into A's frame, so a fixed camera with exposure changes, sensor noise or small jitter does not look like object motion.

### 2. Matching

For every A/B pair:

```
iou = IoU(A.bbox, warp(B.bbox, H))
sim = cosine(A.dino_embedding, B.dino_embedding)
gate = iou >= 0.30 AND sim >= 0.85
```

A Hungarian assignment minimizes `(1 - iou) + (1 - sim)` over gated pairs. A pair must pass **both** gates; the assignment is one-to-one. Every candidate and decision is logged (DEBUG for pair gates, INFO for classification), and the same strings are returned in `DiffResult.decision_log`.

### 3. Classification

| Situation | Result |
|---|---|
| Unmatched in B | `added` |
| Unmatched in A | `removed` |
| Matched, centroid displacement `> 25 px` | `moved` with `dx`, `dy`, distance, compass direction, from/to bboxes |
| Matched, displacement `<= 25 px` | unchanged |

Moves are measured in A's aligned frame, not in raw B pixels. The default 25 px threshold and both gates are configurable in [`config.yaml`](config.yaml).

### 4. Evidence

Each change gets an annotated JPEG:

- **added** — B frame, green box
- **removed** — A frame, red box
- **moved** — B frame, yellow destination, grey source box, arrow

`changes.evidence_frame` stores the path. `GET /evidence/{change_id}` serves it.

## Data model

SQLite schema (see [`versioning/history.py`](versioning/history.py)):

| Table | Purpose |
|---|---|
| `snapshots` | timestamp, frame path, homography to reference, lighting tag |
| `objects` | per-snapshot YOLO boxes, track IDs, SAM 2 mask paths, DINOv2 BLOBs, normalized scene coordinates |
| `changes` | from/to snapshot, `added`/`removed`/`moved`, label, track ID, delta JSON, confidence, evidence frame |

Embeddings are stored as little-endian `float32` BLOBs (384-d). All timestamps are ISO-8601 UTC.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/snapshot` | webcam, multipart upload, or `?frame_path=`; runs perception and stores |
| `GET` | `/timeline` | snapshots ordered by timestamp |
| `GET` | `/diff?from=1&to=2` | changes; computes and persists on first call, `&recompute=true` reruns |
| `GET` | `/evidence/{change_id}` | annotated evidence JPEG |
| `POST` | `/query` | `{"question": "what changed in the last 30 minutes"}` |
| `GET` | `/snapshot/{id}` | metadata + objects |
| `GET` | `/snapshot/{id}/frame` | original frame |
| `GET` | `/health` | liveness + model backends |

## Natural-language query (rule-based)

No LLM. `api/nl_query.py` extracts an intent, an object label (with synonyms) and a time window, then queries the `changes` table.

```text
"what changed on my desk in the last 30 minutes"  -> summary + structured changes
"did the laptop move"                             -> moved? direction, distance
"which object disappeared"                        -> removal list
"what appeared"                                   -> addition list
"where is the cup"                                -> latest normalized position
"where was the bottle last seen"                  -> object-memory fallback
```

## Benchmark

`data/labeled_pairs/` contains **22 pairs** (`pair_00` … `pair_21`) plus `manifest.json`. Each pair has:

```
a.jpg                # before
b.jpg                # after (different exposure / white balance / JPEG noise / camera warp)
ground_truth.json    # {added, removed, moved, unchanged, lighting}
detections.json      # real YOLO11n boxes + real DINOv2 embeddings, pinned per frame
```

Objects are cut from COCO128 with GrabCut, composited onto a procedural desk with fixed ORB fiducials, then rendered under independent lighting and small camera transforms. Perception is real: YOLO11n produces the boxes and DINOv2 ViT-S/14 produces the embeddings. Pinning one detection per intended object keeps the benchmark's inventory closed; a pair is rejected if the detector misses an intended object.

Two pairs are **negative** (lighting-only, zero changes) to measure false alarms. See [`data/labeled_pairs/README.md`](data/labeled_pairs/README.md) and regenerate with:

```bash
python scripts/generate_labeled_pairs.py --pairs 22 --seed 7 --force
```

**Metrics definition.** A predicted change is a TP if class + label match a ground-truth change and the relevant bbox IoU is `>= 0.30`. FPR is event-level: `FP / (FP + TN)`, where TN is the number of objects that are present unchanged in both snapshots. Full tables: [`docs/metrics.md`](docs/metrics.md).

## Repository layout

```text
echoframe/
├── perception/
│   ├── detector.py       # YOLO11 wrapper -> List[Detection] (+ ONNX backend)
│   ├── embedder.py       # DINOv2 wrapper (+ classical offline fallback)
│   ├── onnx_backends.py  # bundled YOLO11n + DINOv2 ONNX inference
│   ├── segmentation.py   # SAM 2 masks per detection
│   └── tracker.py        # ByteTrack stable IDs
├── spatial/
│   ├── alignment.py      # ORB + RANSAC homography, bbox warping
│   └── scene_graph.py    # normalized scene coordinates + relations
├── versioning/
│   ├── snapshots.py      # capture, persist, load snapshots
│   ├── scene_diff.py     # added/removed/moved engine + evidence
│   └── history.py        # SQLite schema + queries
├── memory/object_memory.py
├── api/main.py           # FastAPI
├── api/nl_query.py       # rule-based NL parser
├── dashboard/app.py      # Streamlit
├── tests/                # scene diff, alignment, metrics, query
├── docs/metrics.md
├── data/labeled_pairs/
├── models/               # pretrained ONNX exports (YOLO11n, DINOv2 ViT-S/14)
├── scripts/              # demo, CLI, benchmark generator
├── config.yaml
├── requirements.txt
├── Makefile
└── README.md
```

## Tests

```bash
pytest                    # all tests
pytest tests/test_scene_diff.py -q
pytest tests/test_alignment.py -q
pytest tests/test_metrics.py -q
```

The suite covers added/removed/moved, evidence files, DB persistence, embedding and IoU gates, configurable move threshold, synthetic homography recovery, lighting robustness, real ONNX YOLO11/DINOv2/ByteTrack smoke tests, NL intents, object memory, and the 22-pair benchmark gates.

GitHub Actions runs the same suite on Python 3.10 and 3.12 using the ONNX-only runtime in [`requirements-ci.txt`](requirements-ci.txt), then enforces the benchmark gates and uploads `docs/metrics.md`.

## Configuration

All thresholds are in [`config.yaml`](config.yaml). Key knobs:

```yaml
diff:
  iou_threshold: 0.30
  embedding_threshold: 0.85
  move_threshold_px: 25.0
  min_confidence: 0.25
alignment:
  max_features: 4000
  ransac_threshold: 5.0
  min_inliers: 12
```

Point the API at another config with `ECHOFRAME_CONFIG=/path/to/config.yaml`.

## Design notes and limits

- **Fixed camera.** Alignment handles small shifts, exposure and white balance; large viewpoint changes are outside the MVP.
- **Move range.** Because the contract requires IoU `> 0.30`, a move larger than roughly half the object's size is reported as remove+add rather than moved. This is deliberate and tested; an optional continuity pass exists in config for future work.
- **SAM 2 weights.** The real path uses Ultralytics SAM 2. If weights cannot be downloaded, bbox masks are used and `Detection.meta["mask_source"]` says so; the diff does not depend on masks.
- **No LLM.** NL answers are deterministic regex/rule decisions over the change table.
- **No raw-pixel diff.** The only pixel-level operations are feature extraction, mask extraction and drawing evidence.

## Definition of done

- [x] `pytest` green
- [x] `docs/metrics.md` with precision `>= 0.75`, recall `>= 0.70`, FPR `<= 0.20`
- [x] 22 labeled pairs (>= 20)
- [x] Evidence frame + bbox for every change
- [x] SQLite snapshots + objects + changes
- [x] Lighting-robust DINOv2 + homography diff
- [x] FastAPI and Streamlit
- [x] `make eval` reproduces the metrics
- [x] `CHANGELOG.md` milestones as visual commits

## License

MIT. Pretrained weights remain under their original licenses (Ultralytics YOLO11, Meta SAM 2, Meta DINOv2).
