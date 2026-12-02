"""Perception smoke tests: real ONNX YOLO11, DINOv2 and ByteTrack."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import DetectorCfg, EmbedderCfg
from perception.detector import Detection, YOLODetector
from perception.embedder import build_embedder, cosine_similarity
from perception.tracker import ByteTrackTracker

ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / "data" / "labeled_pairs" / "pair_00" / "a.jpg"


def test_yolo11_onnx_detects_desk_objects() -> None:
    if not PAIR.exists():
        import pytest

        pytest.skip("labeled pair not generated")
    frame = cv2.imread(str(PAIR))
    detector = YOLODetector(DetectorCfg(backend="onnx", confidence=0.25))
    detections = detector.detect(frame)
    assert detector.backend_name == "onnx"
    assert detections, "YOLO11 ONNX found no objects on the desk pair"
    for det in detections:
        assert det.label
        assert det.confidence >= 0.25
        x1, y1, x2, y2 = det.bbox
        assert x2 > x1 and y2 > y1


def test_dinov2_is_lighting_robust() -> None:
    if not PAIR.exists():
        import pytest

        pytest.skip("labeled pair not generated")
    frame = cv2.imread(str(PAIR))
    embedder = build_embedder(EmbedderCfg(backend="onnx"))
    bbox = (120, 120, 360, 360)
    base = embedder.embed(frame, bbox)
    brighter = np.clip(frame.astype(np.float32) * 1.3 + 12, 0, 255).astype(np.uint8)
    darker = np.clip(frame.astype(np.float32) * 0.7 + 4, 0, 255).astype(np.uint8)
    assert base.shape == (384,)
    assert cosine_similarity(base, embedder.embed(brighter, bbox)) > 0.90
    assert cosine_similarity(base, embedder.embed(darker, bbox)) > 0.90


def test_bytetrack_keeps_ids_stable() -> None:
    tracker = ByteTrackTracker()
    ids = []
    for offset in (0, 4, 8, 12, 16):
        detections = [
            Detection("cup", (100 + offset, 100, 160 + offset, 160), 0.9),
            Detection("book", (400, 200, 480, 260), 0.85),
        ]
        tracker.update(detections)
        ids.append(tuple(d.track_id for d in detections))
    assert len(set(ids)) == 1, f"track IDs changed across frames: {ids}"
    assert ids[0][0] is not None and ids[0][1] is not None
