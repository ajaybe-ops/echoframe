"""Homography tests: synthetic shift, lighting robustness, bbox warping."""

from __future__ import annotations

import cv2
import numpy as np

from spatial.alignment import (
    align_frames,
    estimate_homography,
    warp_bbox,
    warp_points,
)
from tests.conftest import textured_background


def _shift(frame: np.ndarray, tx: float, ty: float) -> np.ndarray:
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT)


def test_recovers_synthetic_shift() -> None:
    ref = textured_background(11)
    target = _shift(ref, 23, -14)
    result = estimate_homography(ref, target)
    assert result.success, result.reason
    assert result.method == "orb+ransac"
    assert result.inliers >= 20
    assert result.reprojection_error is not None and result.reprojection_error < 2.0

    points = np.array([[100.0, 100.0], [500.0, 300.0], [300.0, 450.0]])
    mapped = warp_points(result.homography, points)
    # target point -> reference point means subtracting the applied shift.
    assert np.allclose(mapped, points - np.array([23.0, -14.0]), atol=2.0)


def test_survives_lighting_change() -> None:
    ref = textured_background(12)
    darker = np.clip(ref.astype(np.float32) * 0.55 + 10, 0, 255).astype(np.uint8)
    target = _shift(darker, -12, 9)
    result = align_frames(ref, target)
    assert result.success, result.reason
    assert result.inliers >= 20


def test_bbox_warp_matches_point_warp() -> None:
    ref = textured_background(13)
    target = _shift(ref, 15, 8)
    result = estimate_homography(ref, target)
    assert result.success
    box = (100.0, 80.0, 200.0, 180.0)
    warped = warp_bbox(result.homography, box)
    expected = warp_points(
        result.homography,
        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
    )
    assert np.allclose(
        warped,
        [expected[:, 0].min(), expected[:, 1].min(), expected[:, 0].max(), expected[:, 1].max()],
        atol=1e-6,
    )


def test_blank_frames_fall_back_to_identity() -> None:
    blank = np.full((240, 320, 3), 127, np.uint8)
    result = estimate_homography(blank, blank)
    assert result.success is False
    assert result.method == "identity"
    assert np.allclose(result.homography, np.eye(3))


def test_invalid_homography_is_rejected() -> None:
    ref = textured_background(14)
    # A frame that is mostly unrelated noise still must not return a wild H.
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, ref.shape, dtype=np.uint8)
    result = estimate_homography(ref, noise)
    if result.success:
        assert abs(np.linalg.det(result.homography[:2, :2])) > 0.05
        assert result.inliers >= 12
    else:
        assert result.method in {"identity", "none"}
