# Changelog

Every milestone is a **visual commit**: a state change you can inspect, not just a refactor. Dates are UTC.

## v0.7.0 — 2026-12-02 — Memory + language

- Added `memory/object_memory.py`: last-known normalized position per tracked object ID, JSON persistence, DB rehydration.
- Added rule-based NL query layer (`api/nl_query.py`) for summary, moved, disappeared, appeared and where intents.
- Added `/query` endpoint and dashboard query box.
- Tests: `tests/test_query.py`.

## v0.6.0 — 2026-12-02 — Interfaces

- FastAPI: `/snapshot`, `/timeline`, `/diff`, `/evidence/{id}`, `/query`, `/snapshot/{id}`, `/health`.
- Streamlit dashboard: timeline, side-by-side colored diff, evidence gallery, live capture, decision trace.
- API loads only through the service; the dashboard never touches SQLite directly.
- CLI: `scripts/echoframe.py snapshot|timeline|diff|query`.

## v0.5.0 — 2026-12-02 — Measured

- Added 22-pair labeled benchmark with real YOLO11n detections and DINOv2 ViT-S/14 embeddings.
- Added `tests/test_metrics.py`: per-class precision/recall/F1 and event-level FPR; writes `docs/metrics.md`; CI gates precision >= 0.75 and recall >= 0.70, FPR <= 0.20.
- Included two lighting-only negative pairs for false-alarm measurement.
- Added benchmark generator with GrabCut object crops, procedural desk, ORB fiducials and independent relighting.

## v0.4.0 — 2026-12-02 — State change

- Implemented `versioning/scene_diff.py`: ORB+homography warping, IoU x DINOv2 cost matrix, Hungarian one-to-one assignment, two-gate matching, added/removed/moved classification.
- Annotated evidence frames for every change; green/red/yellow boxes and move arrows.
- Added decision logging and configurable thresholds.
- Tests: `tests/test_scene_diff.py` including embedding gate, IoU gate, move threshold, DB roundtrip.

## v0.3.0 — 2026-12-02 — Alignment

- Implemented ORB + RANSAC homography (`spatial/alignment.py`) with CLAHE, ratio test, matrix validation and identity fallback.
- Added normalized scene coordinates and a small spatial scene graph.
- Tests: synthetic shift recovery, lighting robustness, bbox warping, blank-frame fallback.

## v0.2.0 — 2026-12-02 — Perception

- YOLO11 wrapper (`perception/detector.py`) returning `List[Detection]`.
- ByteTrack wrapper (`perception/tracker.py`) for stable IDs via supervision.
- SAM 2 wrapper (`perception/segmentation.py`) producing per-object masks, with explicit bbox fallback.
- DINOv2 wrapper (`perception/embedder.py`) + bundled ONNX backends for PyTorch-blocked machines.
- Added snapshot persistence: frames, masks, embeddings, normalized coordinates.

## v0.1.0 — 2026-12-02 — The history exists

- Created SQLite schema exactly as specified: `snapshots`, `objects`, `changes`, indexes.
- Added typed configuration (`config.py`, `config.yaml`) and deterministic paths.
- Added `versioning/snapshots.py` and `versioning/history.py`.
- Runnable before any computer vision: create DB, insert snapshots/objects/changes, query timeline.
