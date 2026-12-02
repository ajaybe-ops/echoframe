"""Snapshot-to-snapshot alignment with ORB features + RANSAC homography.

``estimate_homography(reference, target)`` estimates H such that

    point_in_reference ~= H @ point_in_target

which is the direction the diff engine needs: target (B) objects are warped
into the reference (A) frame before matching.  ORB is run on CLAHE-equalized
grayscale images so ordinary lighting changes do not destroy matching.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from config import AlignmentCfg

log = logging.getLogger(__name__)

IDENTITY = np.eye(3, dtype=np.float64)


@dataclass
class AlignmentResult:
    homography: np.ndarray
    success: bool
    method: str
    inliers: int = 0
    matches: int = 0
    reprojection_error: float | None = None
    reason: str | None = None
    source: str = "orb"
    extra: dict = field(default_factory=dict)

    @property
    def matrix(self) -> list[list[float]]:
        return np.asarray(self.homography, dtype=float).tolist()

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "method": self.method,
            "inliers": self.inliers,
            "matches": self.matches,
            "reprojection_error": self.reprojection_error,
            "reason": self.reason,
            "homography": self.matrix,
        }


def _gray(image: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return gray


def _valid_homography(H: np.ndarray, ref_shape: tuple[int, int], tgt_shape: tuple[int, int]) -> tuple[bool, str]:
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False, "non-finite homography"
    if abs(H[2, 2]) < 1e-9:
        return False, "degenerate homography"
    H = H / H[2, 2]
    det = float(np.linalg.det(H[:2, :2]))
    if abs(det) < 1e-4:
        return False, f"degenerate affine block (det={det:.2e})"
    h_ref, w_ref = ref_shape
    h_tgt, w_tgt = tgt_shape
    corners = np.array(
        [[[0, 0], [w_tgt, 0], [w_tgt, h_tgt], [0, h_tgt]]], dtype=np.float32
    )
    mapped = cv2.perspectiveTransform(corners, H.astype(np.float64))[0]
    if not np.all(np.isfinite(mapped)):
        return False, "corners mapped to infinity"
    area = abs(cv2.contourArea(mapped.astype(np.float32)))
    ref_area = float(w_ref * h_ref)
    tgt_area = float(w_tgt * h_tgt)
    if area < 0.20 * min(ref_area, tgt_area) or area > 4.0 * max(ref_area, tgt_area):
        return False, f"implausible warped area ratio ({area / max(tgt_area, 1):.2f})"
    if np.mean(mapped[:, 0]) < -0.25 * w_ref or np.mean(mapped[:, 0]) > 1.25 * w_ref:
        return False, "warped frame outside reference"
    if np.mean(mapped[:, 1]) < -0.25 * h_ref or np.mean(mapped[:, 1]) > 1.25 * h_ref:
        return False, "warped frame outside reference"
    return True, "ok"


def estimate_homography(
    reference: np.ndarray,
    target: np.ndarray,
    cfg: AlignmentCfg | None = None,
    *,
    allow_identity_fallback: bool | None = None,
) -> AlignmentResult:
    cfg = cfg or AlignmentCfg()
    if reference is None or target is None or reference.size == 0 or target.size == 0:
        return AlignmentResult(IDENTITY.copy(), False, "identity", reason="empty frame")

    gray_ref = _gray(reference, cfg.use_clahe)
    gray_tgt = _gray(target, cfg.use_clahe)
    orb = cv2.ORB_create(nfeatures=int(cfg.max_features), fastThreshold=12)
    kp_ref, des_ref = orb.detectAndCompute(gray_ref, None)
    kp_tgt, des_tgt = orb.detectAndCompute(gray_tgt, None)
    if des_ref is None or des_tgt is None or len(kp_ref) < 8 or len(kp_tgt) < 8:
        return _fallback(reference, target, cfg, allow_identity_fallback, "not enough ORB features")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw = matcher.knnMatch(des_tgt, des_ref, k=2)
    except cv2.error as exc:  # pragma: no cover - defensive
        return _fallback(reference, target, cfg, allow_identity_fallback, f"matcher error: {exc}")

    good = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < cfg.ratio_test * n.distance:
            good.append(m)
    if len(good) < 4:
        return _fallback(
            reference, target, cfg, allow_identity_fallback, f"only {len(good)} ratio-test matches"
        )

    pts_tgt = np.float32([kp_tgt[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_ref = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(
        pts_tgt, pts_ref, cv2.RANSAC, float(cfg.ransac_threshold), maxIters=5000, confidence=0.995
    )
    if H is None or mask is None:
        return _fallback(reference, target, cfg, allow_identity_fallback, "RANSAC found no model")

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(inlier_mask.sum())
    if inliers < max(4, int(cfg.min_inliers)):
        return _fallback(
            reference,
            target,
            cfg,
            allow_identity_fallback,
            f"only {inliers} inliers (need {cfg.min_inliers})",
        )

    valid, why = _valid_homography(H, gray_ref.shape[:2], gray_tgt.shape[:2])
    if not valid:
        return _fallback(reference, target, cfg, allow_identity_fallback, why)

    projected = cv2.perspectiveTransform(pts_tgt[inlier_mask], H)
    err = float(np.mean(np.linalg.norm(projected - pts_ref[inlier_mask], axis=2)))
    log.info(
        "alignment ok: matches=%d inliers=%d reproj=%.2fpx method=orb",
        len(good),
        inliers,
        err,
    )
    return AlignmentResult(
        homography=H,
        success=True,
        method="orb+ransac",
        inliers=inliers,
        matches=len(good),
        reprojection_error=round(err, 3),
        reason="ok",
    )


def _fallback(
    reference: np.ndarray,
    target: np.ndarray,
    cfg: AlignmentCfg,
    allow_identity_fallback: bool | None,
    reason: str,
) -> AlignmentResult:
    allowed = cfg.allow_identity_fallback if allow_identity_fallback is None else allow_identity_fallback
    log.warning("alignment failed (%s); %s", reason, "using identity" if allowed else "no fallback")
    return AlignmentResult(
        homography=IDENTITY.copy() if allowed else np.full((3, 3), np.nan),
        success=False,
        method="identity" if allowed else "none",
        reason=reason,
    )


def warp_points(H: np.ndarray, points: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(arr, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def warp_bbox(H: np.ndarray, bbox: Sequence[float]) -> list[float]:
    """Warp an axis-aligned box and return the axis-aligned hull."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    pts = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
    mapped = cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)
    return [
        float(mapped[:, 0].min()),
        float(mapped[:, 1].min()),
        float(mapped[:, 0].max()),
        float(mapped[:, 1].max()),
    ]


def warp_image(image: np.ndarray, H: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(image, np.asarray(H, dtype=np.float64), (shape[1], shape[0]))


def align_frames(reference: np.ndarray, target: np.ndarray, cfg: AlignmentCfg | None = None) -> AlignmentResult:
    """Convenience alias with an explicit intent-revealing name."""
    return estimate_homography(reference, target, cfg)
