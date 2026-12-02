"""DINOv2 appearance embeddings with a deterministic classical fallback.

Primary backend: ``vit_small_patch14_dinov2.lvd142m`` through timm (no training,
pretrained weights only, 384-d CLS embedding).

Fallback backend: a 384-d lighting-robust descriptor built from HSV and Lab
histograms plus a spatial gradient histogram.  It exists so the repository is
runnable offline; ``backend: dinov2`` forces the real model and fails loudly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from config import EmbedderCfg
from perception.detector import Detection

log = logging.getLogger(__name__)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return arr / norm


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    if a.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


class DinoV2Embedder:
    """Pretrained DINOv2 ViT-S/14 image encoder."""

    dimension = 384
    name = "dinov2_vits14"

    def __init__(self, cfg: EmbedderCfg | None = None) -> None:
        self.cfg = cfg or EmbedderCfg()
        try:
            import timm
            import torch
        except ImportError as exc:  # pragma: no cover - environment specific
            raise RuntimeError("timm and torch are required for DINOv2 embeddings") from exc
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("loading DINOv2 %s on %s", self.cfg.model, self.device)
        self.model = timm.create_model(
            self.cfg.model, pretrained=True, num_classes=0, img_size=self.cfg.image_size
        )
        self.model.eval().to(self.device)
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _prepare(self, image: np.ndarray) -> "np.ndarray":
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[0] < 8 or image.shape[1] < 8:
            image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = cv2.resize(
            rgb, (self.cfg.image_size, self.cfg.image_size), interpolation=cv2.INTER_AREA
        )
        rgb = (rgb - self._mean) / self._std
        return np.transpose(rgb, (2, 0, 1))

    def embed(self, image: np.ndarray, bbox: Sequence[float] | None = None, mask: np.ndarray | None = None) -> np.ndarray:
        crop = _crop(image, bbox)
        if mask is not None and bbox is not None:
            crop = _mask_background(crop, mask, bbox)
        tensor = self._torch.from_numpy(self._prepare(crop)).unsqueeze(0).to(self.device)
        with self._torch.no_grad():
            feat = self.model(tensor)
        return l2_normalize(feat[0].detach().cpu().numpy())

    def embed_detections(self, image: np.ndarray, detections: list[Detection]) -> list[Detection]:
        for det in detections:
            det.embedding = self.embed(image, det.bbox, det.mask)
        return detections


class ClassicalEmbedder:
    """Offline 384-d descriptor.  Not DINOv2; explicitly labelled as fallback."""

    dimension = 384
    name = "classical_histogram"

    def __init__(self, cfg: EmbedderCfg | None = None) -> None:
        self.cfg = cfg or EmbedderCfg()

    def embed(self, image: np.ndarray, bbox: Sequence[float] | None = None, mask: np.ndarray | None = None) -> np.ndarray:
        crop = _crop(image, bbox)
        if crop.size == 0:
            return np.zeros(self.dimension, dtype=np.float32)
        crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        hsv_hist = cv2.calcHist([hsv], [0, 1], None, [24, 6], [0, 180, 0, 256])
        lab_hist = cv2.calcHist([lab], [1, 2], None, [12, 12], [0, 256, 0, 256])

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        angle = (np.arctan2(gy, gx) + np.pi) * (180.0 / np.pi)  # 0..360
        # 12 spatial cells x 8 orientation bins = 96
        cells = []
        for ry in range(3):
            for rx in range(4):
                m = magnitude[ry * 32 : (ry + 1) * 32, rx * 24 : (rx + 1) * 24]
                a = angle[ry * 32 : (ry + 1) * 32, rx * 24 : (rx + 1) * 24]
                hist, _ = np.histogram(a, bins=8, range=(0, 360), weights=m)
                cells.append(cv2.normalize(hist.astype(np.float32), None).reshape(-1))
        grad = np.concatenate(cells, axis=0)

        # 144 + 144 + 96 = 384, matching DINOv2 ViT-S/14 for BLOB compatibility.
        blocks = [
            l2_normalize(hsv_hist.reshape(-1)),
            l2_normalize(lab_hist.reshape(-1)),
            l2_normalize(grad),
        ]
        return l2_normalize(np.concatenate(blocks, axis=0))

    def embed_detections(self, image: np.ndarray, detections: list[Detection]) -> list[Detection]:
        for det in detections:
            det.embedding = self.embed(image, det.bbox, det.mask)
        return detections


def _crop(image: np.ndarray, bbox: Sequence[float] | None, pad: float = 0.06) -> np.ndarray:
    if bbox is None:
        return image
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1i = int(max(0, x1 - pad * bw))
    y1i = int(max(0, y1 - pad * bh))
    x2i = int(min(w, x2 + pad * bw))
    y2i = int(min(h, y2 + pad * bh))
    crop = image[y1i:y2i, x1i:x2i]
    return crop if crop.size else image


def _mask_background(crop: np.ndarray, mask: np.ndarray, bbox: Sequence[float], pad: float = 0.06) -> np.ndarray:
    """Replace pixels outside the mask with the crop mean to focus the encoder."""
    h, w = crop.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1i = int(max(0, x1 - pad * bw))
    y1i = int(max(0, y1 - pad * bh))
    x2i = int(min(mask.shape[1], x2 + pad * bw))
    y2i = int(min(mask.shape[0], y2 + pad * bh))
    sub = mask[y1i:y2i, x1i:x2i]
    if sub.shape[:2] != (h, w):
        sub = cv2.resize(sub.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if not sub.any():
        return crop
    mean = crop.reshape(-1, 3).mean(axis=0)
    out = crop.copy()
    out[~sub.astype(bool)] = mean
    return out


def build_embedder(cfg: EmbedderCfg | None = None):
    cfg = cfg or EmbedderCfg()
    backend = (cfg.backend or "auto").lower()
    if backend == "classical":
        log.info("using classical embedding fallback")
        return ClassicalEmbedder(cfg)
    if backend in {"auto", "dinov2", "onnx"}:
        errors: list[str] = []
        if backend in {"auto", "dinov2"}:
            try:
                import torch  # noqa: F401

                return DinoV2Embedder(cfg)
            except Exception as exc:  # pragma: no cover - depends on model availability
                errors.append(f"torch/timm: {exc}")
                log.warning("PyTorch DINOv2 unavailable (%s)", exc)
        try:
            from perception.onnx_backends import DinoV2OnnxEmbedder

            return DinoV2OnnxEmbedder(cfg)
        except Exception as exc:
            errors.append(f"onnx: {exc}")
            log.warning("ONNX DINOv2 unavailable (%s)", exc)
        if backend in {"dinov2", "onnx"}:
            raise RuntimeError("DINOv2 unavailable; " + "; ".join(errors))
        log.warning("all DINOv2 backends unavailable; using classical fallback")
        return ClassicalEmbedder(cfg)
    raise ValueError(f"unknown embedder backend: {backend}")
