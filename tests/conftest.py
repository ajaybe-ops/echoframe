"""Shared test fixtures: synthetic desk frames, manual embeddings, temp config."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EchoConfig  # noqa: E402
from perception.detector import Detection  # noqa: E402
from versioning.snapshots import Snapshot  # noqa: E402

W, H = 640, 480


def textured_background(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((H, W, 3), 205, np.uint8)
    for _ in range(70):
        x, y = int(rng.integers(0, W - 50)), int(rng.integers(0, H - 50))
        w, h = int(rng.integers(8, 45)), int(rng.integers(8, 45))
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    cv2.putText(frame, "ECHOFRAME TEST", (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return frame


def draw_object(frame: np.ndarray, bbox, color=(30, 90, 180), label: str = "") -> None:
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    if label:
        cv2.putText(frame, label, (x1 + 4, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def embedding(seed: int, dim: int = 384) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def make_snapshot(
    frame: np.ndarray,
    specs: list[tuple[str, tuple[float, float, float, float], int]],
    *,
    snapshot_id: int = 1,
    ts: str = "2026-01-01T00:00:00+00:00",
) -> Snapshot:
    objects = []
    for label, bbox, emb_seed in specs:
        objects.append(
            Detection(
                label=label,
                bbox=tuple(float(v) for v in bbox),
                confidence=0.95,
                embedding=embedding(emb_seed),
            )
        )
    return Snapshot(
        id=snapshot_id,
        ts=ts,
        frame_path=f"frame_{snapshot_id}.jpg",
        width=W,
        height=H,
        objects=objects,
        frame=frame,
    )


@pytest.fixture
def cfg(tmp_path: Path) -> EchoConfig:
    config = EchoConfig()
    config.root = tmp_path
    config.paths.db_path = "data/echoframe.db"
    config.paths.snapshots_dir = "data/snapshots"
    config.paths.masks_dir = "data/masks"
    config.paths.evidence_dir = "data/evidence"
    config.paths.data_dir = "data"
    config.diff.min_confidence = 0.25
    config.alignment.min_inliers = 8
    config.ensure_dirs()
    return config
