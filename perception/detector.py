"""YOLO11 detector wrapper.

Ultralytics is imported lazily: the diff engine and the benchmark suite do not
need model weights, only the API does.  ``Detection`` is the currency passed
between perception, snapshots, tracking and the diff engine.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from config import DetectorCfg

log = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]


@dataclass
class Detection:
    label: str
    bbox: BBox
    confidence: float = 1.0
    mask: np.ndarray | None = field(default=None, repr=False, compare=False)
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False)
    track_id: int | None = None
    id: int | None = None
    mask_path: str | None = None
    scene_xy: tuple[float, float] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- geometry
    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    def cropped(self, image: np.ndarray, pad: float = 0.06) -> np.ndarray:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = self.bbox
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        x1 = int(max(0, x1 - pad * bw))
        y1 = int(max(0, y1 - pad * bh))
        x2 = int(min(w, x2 + pad * bw))
        y2 = int(min(h, y2 + pad * bh))
        return image[y1:y2, x1:x2]

    # --------------------------------------------------------- serialization
    def to_record(self, include_embedding: bool = True) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "label": self.label,
            "bbox": [float(v) for v in self.bbox],
            "confidence": float(self.confidence),
            "track_id": self.track_id,
            "id": self.id,
            "mask_path": self.mask_path,
            "scene_xy": list(self.scene_xy) if self.scene_xy is not None else None,
        }
        if include_embedding and self.embedding is not None:
            rec["embedding"] = np.asarray(self.embedding, dtype=np.float32).round(6).tolist()
        return rec

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "Detection":
        emb = rec.get("embedding")
        return cls(
            label=str(rec["label"]),
            bbox=tuple(float(v) for v in rec["bbox"]),  # type: ignore[arg-type]
            confidence=float(rec.get("confidence", 1.0)),
            embedding=np.asarray(emb, dtype=np.float32) if emb is not None else None,
            track_id=rec.get("track_id"),
            id=rec.get("id"),
            mask_path=rec.get("mask_path"),
            scene_xy=tuple(rec["scene_xy"]) if rec.get("scene_xy") else None,
        )

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError(f"bbox must have four values, got {self.bbox!r}")
        x1, y1, x2, y2 = (float(v) for v in self.bbox)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        self.bbox = (x1, y1, x2, y2)


class YOLODetector:
    """Thin, deterministic wrapper around Ultralytics YOLO11.

    Example
    -------
    >>> detector = YOLODetector(DetectorCfg(model="yolo11n.pt", confidence=0.3))
    >>> detections = detector.detect(frame)
    """

    def __init__(self, cfg: DetectorCfg | None = None, model=None) -> None:
        self.cfg = cfg or DetectorCfg()
        self._model = model
        self._names: dict[int, str] | None = None
        self._onnx = None
        self.backend_name: str | None = "ultralytics" if model is not None else None

    @staticmethod
    def _torch_available() -> bool:
        try:
            import torch  # noqa: F401

            return True
        except Exception:  # ImportError or blocked DLLs
            return False

    def _onnx_path(self):
        from config import REPO_ROOT

        path = Path(self.cfg.onnx_model)
        return path if path.is_absolute() else REPO_ROOT / path

    def _ensure_backend(self) -> None:
        if self.backend_name is not None:
            return
        requested = (self.cfg.backend or "auto").lower()
        if requested in {"auto", "ultralytics"} and self._torch_available():
            try:
                self._load()
                self.backend_name = "ultralytics"
                return
            except Exception as exc:
                log.warning("Ultralytics YOLO unavailable (%s)", exc)
                if requested == "ultralytics":
                    raise
        if requested in {"auto", "onnx", "ultralytics"}:
            if self._onnx_path().exists():
                from perception.onnx_backends import YOLOOnnxDetector

                self._onnx = YOLOOnnxDetector(self.cfg)
                self.backend_name = "onnx"
                log.info("YOLO11 backend: ONNX (%s)", self._onnx.path)
                return
            if requested == "onnx":
                raise FileNotFoundError(f"ONNX model not found: {self._onnx_path()}")
        if requested == "ultralytics":
            raise RuntimeError("ultralytics/PyTorch is not available")
        raise RuntimeError(
            "No YOLO11 backend available. Install ultralytics+torch or place "
            f"yolo11n.onnx at {self._onnx_path()}"
        )

    def _load(self):
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - environment specific
                raise RuntimeError(
                    "ultralytics is required for YOLO11 detection: pip install ultralytics"
                ) from exc
            log.info("loading YOLO11 model %s", self.cfg.model)
            self._model = YOLO(self.cfg.model)
        return self._model

    @property
    def names(self) -> dict[int, str]:
        if self._names is None:
            model = self._load()
            self._names = dict(getattr(model, "names", {}) or {})
        return self._names

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        self._ensure_backend()
        if self.backend_name == "onnx":
            return self._onnx.detect(frame)
        model = self._load()
        kwargs: dict[str, Any] = {
            "conf": float(self.cfg.confidence),
            "iou": float(self.cfg.iou),
            "verbose": False,
        }
        if self.cfg.device:
            kwargs["device"] = self.cfg.device
        results = model.predict(frame, **kwargs)
        detections: list[Detection] = []
        allowed = {s.lower() for s in self.cfg.allowed_labels} if self.cfg.allowed_labels else None
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            names = getattr(result, "names", None) or self.names
            for box in boxes:
                xyxy = box.xyxy[0].detach().cpu().numpy() if hasattr(box.xyxy[0], "detach") else np.asarray(box.xyxy[0])
                conf = float(box.conf[0]) if hasattr(box.conf[0], "item") else float(box.conf[0])
                cls_id = int(box.cls[0]) if hasattr(box.cls[0], "item") else int(box.cls[0])
                label = str(names.get(cls_id, cls_id))
                if allowed is not None and label.lower() not in allowed:
                    continue
                if conf < self.cfg.confidence:
                    continue
                detections.append(
                    Detection(label=label, bbox=tuple(float(v) for v in xyxy), confidence=conf)
                )
        log.info("YOLO11 detected %d objects", len(detections))
        return detections

    def detect_batch(self, frames: Iterable[np.ndarray]) -> list[list[Detection]]:
        return [self.detect(f) for f in frames]

    def warmup(self) -> None:
        """Load weights without requiring an image."""
        self._ensure_backend()
        if self.backend_name == "onnx":
            self._onnx.warmup()
        else:
            self._load()


def filter_detections(
    detections: Sequence[Detection],
    *,
    min_confidence: float = 0.0,
    min_area: float = 0.0,
    labels: Iterable[str] | None = None,
) -> list[Detection]:
    allowed = {s.lower() for s in labels} if labels else None
    out = []
    for det in detections:
        if det.confidence < min_confidence or det.area < min_area:
            continue
        if allowed is not None and det.label.lower() not in allowed:
            continue
        out.append(det)
    return out
