"""ONNX backends for YOLO11 and DINOv2.

These are first-class pretrained-model paths, not mocks: the repository ships
exports of Ultralytics YOLO11n and DINOv2 ViT-S/14 so ECHOFRAME works on
machines where PyTorch DLLs are blocked or unavailable.  Ultralytics/timm
remain the default when PyTorch is healthy; this module uses onnxruntime only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from config import DetectorCfg, EmbedderCfg
from perception.detector import Detection
from perception.embedder import l2_normalize

log = logging.getLogger(__name__)

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def _session(path: str | Path):
    import onnxruntime as ort

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX model not found: {path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 0
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _letterbox(image: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = image.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, (float(pad_x), float(pad_y))


class YOLOOnnxDetector:
    name = "yolo11n.onnx"

    def __init__(self, cfg: DetectorCfg | None = None) -> None:
        self.cfg = cfg or DetectorCfg()
        path = Path(self.cfg.onnx_model)
        if not path.is_absolute():
            from config import REPO_ROOT

            path = REPO_ROOT / path
        self.path = path
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.size = int(shape[2]) if isinstance(shape[2], int) else 640
        log.info("YOLO11 ONNX ready: %s (%dpx)", path, self.size)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        padded, scale, (pad_x, pad_y) = _letterbox(frame, self.size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        output = self.session.run(None, {self.input_name: np.ascontiguousarray(blob)})[0]
        preds = np.asarray(output)
        if preds.ndim == 3:
            preds = preds[0]
        # Ultralytics exports (84, N) with 4 cxcywh + 80 class scores.
        if preds.shape[0] == 84:
            preds = preds.T
        if preds.shape[1] < 5:
            return []
        boxes_xywh = preds[:, :4]
        scores_all = preds[:, 4:]
        class_ids = scores_all.argmax(axis=1)
        scores = scores_all[np.arange(len(preds)), class_ids]
        keep = scores >= self.cfg.confidence
        if not keep.any():
            return []
        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        cx, cy, bw, bh = boxes_xywh.T
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale
        h, w = frame.shape[:2]
        xyxy = np.stack([x1, y1, x2, y2], axis=1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w - 1)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h - 1)
        wh = np.stack([xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], axis=1)

        nms_input = np.concatenate([xyxy[:, :2], wh], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(
            nms_input,
            scores.tolist(),
            float(self.cfg.confidence),
            float(self.cfg.iou),
        )
        if len(idxs) == 0:
            return []
        allowed = {s.lower() for s in self.cfg.allowed_labels} if self.cfg.allowed_labels else None
        out: list[Detection] = []
        for idx in np.asarray(idxs).reshape(-1):
            cid = int(class_ids[idx])
            label = COCO_NAMES[cid] if 0 <= cid < len(COCO_NAMES) else str(cid)
            if allowed is not None and label.lower() not in allowed:
                continue
            out.append(
                Detection(
                    label=label,
                    bbox=tuple(float(v) for v in xyxy[idx]),
                    confidence=float(scores[idx]),
                )
            )
        log.info("YOLO11 ONNX detected %d objects", len(out))
        return out

    def warmup(self) -> None:
        self.session.run(
            None,
            {self.input_name: np.zeros((1, 3, self.size, self.size), dtype=np.float32)},
        )


class DinoV2OnnxEmbedder:
    name = "dinov2_vits14_onnx"
    dimension = 384

    def __init__(self, cfg: EmbedderCfg | None = None) -> None:
        self.cfg = cfg or EmbedderCfg()
        from config import REPO_ROOT

        path = Path(self.cfg.onnx_model)
        if not path.is_absolute():
            path = REPO_ROOT / path
        self.path = path
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.size = int(self.cfg.image_size)
        log.info("DINOv2 ONNX ready: %s", path)

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[0] < 8 or image.shape[1] < 8:
            image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_LINEAR)
        h, w = image.shape[:2]
        scale = 256.0 / max(1, min(h, w))
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0 = max(0, (nh - self.size) // 2)
        x0 = max(0, (nw - self.size) // 2)
        crop = resized[y0 : y0 + self.size, x0 : x0 + self.size]
        if crop.shape[0] != self.size or crop.shape[1] != self.size:
            crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - self._mean) / self._std
        return np.transpose(rgb, (2, 0, 1))[None]

    def embed(self, image: np.ndarray, bbox: Sequence[float] | None = None, mask: np.ndarray | None = None) -> np.ndarray:
        from perception.embedder import _crop, _mask_background

        crop = _crop(image, bbox)
        if mask is not None and bbox is not None:
            crop = _mask_background(crop, mask, bbox)
        tensor = np.ascontiguousarray(self._prepare(crop), dtype=np.float32)
        out = self.session.run(None, {self.input_name: tensor})[0]
        arr = np.asarray(out)
        if arr.ndim == 3:
            arr = arr[0, 0]  # CLS token
        elif arr.ndim == 2:
            arr = arr[0]
        return l2_normalize(arr)

    def embed_detections(self, image: np.ndarray, detections: list[Detection]) -> list[Detection]:
        for det in detections:
            det.embedding = self.embed(image, det.bbox, det.mask)
        return detections
