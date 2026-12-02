"""SAM 2 segmentation wrapper.

Given YOLO detections, SAM 2 is prompted with each bounding box and returns a
per-object boolean mask.  Masks are saved as PNGs and referenced by the
``objects.mask_path`` column.  If SAM 2 weights are unavailable and
``allow_bbox_fallback`` is true, a rectangular mask is used and the fact is
recorded in ``Detection.meta["mask_source"]``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from config import SegmentationCfg
from perception.detector import Detection

log = logging.getLogger(__name__)


def bbox_mask(shape: tuple[int, int], bbox: Sequence[float]) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    mask = np.zeros((h, w), dtype=bool)
    mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    return mask


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class SAM2Segmenter:
    def __init__(self, cfg: SegmentationCfg | None = None, model=None) -> None:
        self.cfg = cfg or SegmentationCfg()
        self._model = model
        self._failed = False

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from ultralytics import SAM
        except ImportError as exc:  # pragma: no cover - env specific
            raise RuntimeError("ultralytics is required for SAM 2: pip install ultralytics") from exc
        log.info("loading SAM 2 model %s", self.cfg.model)
        self._model = SAM(self.cfg.model)
        return self._model

    def segment(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return detections
        if not self.cfg.enabled:
            return self._fallback(frame, detections, "segmentation disabled")
        if self._failed:
            return self._fallback(frame, detections, "SAM 2 unavailable (cached failure)")

        boxes = [[float(v) for v in d.bbox] for d in detections]
        try:
            model = self._load()
            results = model.predict(frame, bboxes=boxes, verbose=False)
            masks = None
            if results:
                result = results[0]
                if getattr(result, "masks", None) is not None:
                    masks = _to_numpy(result.masks.data)
            if masks is None or len(masks) == 0:
                return self._fallback(frame, detections, "SAM 2 returned no masks")
            if masks.shape[0] != len(detections):
                # Some versions return exactly the prompted count; if not, use the
                # largest matching mask per box via IoU is overkill for the MVP.
                if masks.shape[0] < len(detections):
                    return self._fallback(frame, detections, "SAM 2 mask count mismatch")
            for det, mask in zip(detections, masks):
                m = mask.astype(bool)
                if m.shape != frame.shape[:2]:
                    m = cv2.resize(
                        m.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                det.mask = m
                det.meta["mask_source"] = "sam2"
            log.info("SAM 2 produced %d masks", len(detections))
        except Exception as exc:  # pragma: no cover - model download/runtime
            log.warning("SAM 2 failed (%s); disabling SAM 2 for this process", exc)
            self._failed = True
            return self._fallback(frame, detections, f"SAM 2 error: {exc}")
        return detections

    def _fallback(self, frame: np.ndarray, detections: list[Detection], reason: str) -> list[Detection]:
        if not self.cfg.allow_bbox_fallback:
            raise RuntimeError(f"segmentation failed and bbox fallback is disabled: {reason}")
        log.warning("using bbox masks: %s", reason)
        for det in detections:
            det.mask = bbox_mask(frame.shape[:2], det.bbox)
            det.meta["mask_source"] = "bbox_fallback"
        return detections


def save_mask(mask: np.ndarray | None, path: str | Path) -> Path | None:
    if mask is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))
    return path


def save_masks(
    detections: Sequence[Detection],
    masks_dir: str | Path,
    prefix: str,
) -> list[Path | None]:
    masks_dir = Path(masks_dir)
    out: list[Path | None] = []
    for idx, det in enumerate(detections):
        label = "".join(c if c.isalnum() else "_" for c in det.label.lower())
        path = masks_dir / f"{prefix}_{idx:03d}_{label}.png"
        saved = save_mask(det.mask, path)
        if saved is not None:
            det.mask_path = str(saved)
        out.append(saved)
    return out


def stamp_masks_from_disk(detections: Sequence[Detection]) -> None:
    """Re-hydrate masks referenced by a snapshot for optional mask-aware diffing."""
    for det in detections:
        if det.mask is None and det.mask_path:
            mask = cv2.imread(str(det.mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                det.mask = mask > 127
