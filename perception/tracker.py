"""ByteTrack wrapper for stable object IDs across frames.

Uses ``supervision.ByteTrack`` (the reference Python implementation of
ByteTrack).  A tiny IoU tracker keeps the demo alive if supervision is not
installed, but the real ByteTrack path is the default.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import TrackerCfg
from perception.detector import Detection

log = logging.getLogger(__name__)


def _iou(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


class _IoUTracker:
    """Minimal fallback.  Keeps IDs stable under small camera motion."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks: dict[int, dict[str, Any]] = {}
        self.next_id = 1

    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[Detection]:
        for det in detections:
            best_id, best_iou = None, self.iou_threshold
            for tid, state in self.tracks.items():
                score = _iou(det, state["det"])
                if state["age"] <= self.max_age and score >= best_iou:
                    best_id, best_iou = tid, score
            if best_id is None:
                best_id = self.next_id
                self.next_id += 1
            det.track_id = best_id
            self.tracks[best_id] = {"det": det, "age": 0}
        for tid, state in list(self.tracks.items()):
            state["age"] += 1
            if state["age"] > self.max_age:
                del self.tracks[tid]
        return detections


class ByteTrackTracker:
    """Stable IDs via ByteTrack; returns copies annotated with ``track_id``."""

    def __init__(self, cfg: TrackerCfg | None = None, tracker=None) -> None:
        self.cfg = cfg or TrackerCfg()
        self._tracker = tracker
        self._fallback: _IoUTracker | None = None
        self._bytetrack = None

    def _load(self):
        if self._tracker is not None:
            return self._tracker
        try:
            import supervision as sv
        except ImportError:
            log.warning("supervision not installed; using IoU tracker fallback")
            self._fallback = self._fallback or _IoUTracker()
            return None
        self._bytetrack = sv
        self._tracker = sv.ByteTrack(
            track_activation_threshold=float(self.cfg.track_activation_threshold),
            lost_track_buffer=int(self.cfg.lost_track_buffer),
            minimum_matching_threshold=float(self.cfg.minimum_matching_threshold),
            frame_rate=int(self.cfg.frame_rate),
        )
        log.info("ByteTrack initialised")
        return self._tracker

    def update(self, detections: list[Detection], frame: np.ndarray | None = None) -> list[Detection]:
        if not detections:
            # Still advance the tracker so tracks expire correctly.
            self._flush_empty()
            return []
        tracker = self._load()
        if tracker is None:
            return self._fallback.update(detections, frame)  # type: ignore[union-attr]

        sv = self._bytetrack
        xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
        confidence = np.array([d.confidence for d in detections], dtype=np.float32)
        class_id = np.zeros(len(detections), dtype=int)
        sv_dets = sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
        tracked = tracker.update_with_detections(sv_dets)
        if tracked is None or len(tracked) == 0:
            return detections

        tracked_boxes = [Detection("_", tuple(map(float, box))) for box in tracked.xyxy]
        ids = tracked.tracker_id
        # ByteTrack preserves input order for matched detections; still map by IoU
        # so masks/embeddings follow the right object.
        used: set[int] = set()
        for idx, tbox in enumerate(tracked_boxes):
            best_j, best_iou = None, 0.0
            for j, det in enumerate(detections):
                if j in used:
                    continue
                score = _iou(tbox, det)
                if score > best_iou:
                    best_j, best_iou = j, score
            if best_j is not None and best_iou >= 0.2:
                detections[best_j].track_id = int(ids[idx]) if ids is not None else None
                used.add(best_j)
        return detections

    def _flush_empty(self) -> None:
        tracker = self._tracker
        if tracker is not None:
            try:
                import supervision as sv

                tracker.update_with_detections(sv.Detections.empty())
            except Exception:  # pragma: no cover - version-specific
                pass
        elif self._fallback is not None:
            self._fallback.update([])

    def reset(self) -> None:
        self._tracker = None
        self._fallback = None
        self._bytetrack = None
