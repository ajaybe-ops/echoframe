"""Typed configuration loader for ECHOFRAME.

Every tunable in the diff engine is public here and mirrored in config.yaml.
Relative paths are resolved against the directory containing the config file,
so the API, dashboard, tests and CLI behave the same from any working dir.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


@dataclass
class PathsCfg:
    data_dir: str = "data"
    snapshots_dir: str = "data/snapshots"
    masks_dir: str = "data/masks"
    evidence_dir: str = "data/evidence"
    db_path: str = "data/echoframe.db"
    reference_frame: str | None = None


@dataclass
class CaptureCfg:
    index: int = 0
    width: int = 1280
    height: int = 720
    warmup_frames: int = 5


@dataclass
class DetectorCfg:
    model: str = "yolo11n.pt"
    backend: str = "auto"          # auto | ultralytics | onnx
    onnx_model: str = "models/yolo11n.onnx"
    confidence: float = 0.25
    iou: float = 0.5
    device: str | None = None
    allowed_labels: list[str] | None = None


@dataclass
class SegmentationCfg:
    model: str = "sam2_b.pt"
    enabled: bool = True
    allow_bbox_fallback: bool = True


@dataclass
class EmbedderCfg:
    backend: str = "auto"          # auto | dinov2 | onnx | classical
    model: str = "vit_small_patch14_dinov2.lvd142m"
    onnx_model: str = "models/dinov2-small.onnx"
    image_size: int = 224


@dataclass
class TrackerCfg:
    enabled: bool = True
    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 30
    minimum_matching_threshold: float = 0.8
    frame_rate: int = 30


@dataclass
class AlignmentCfg:
    max_features: int = 4000
    ratio_test: float = 0.75
    ransac_threshold: float = 5.0
    min_inliers: int = 12
    use_clahe: bool = True
    allow_identity_fallback: bool = True


@dataclass
class DiffCfg:
    iou_threshold: float = 0.30
    embedding_threshold: float = 0.85
    move_threshold_px: float = 25.0
    min_confidence: float = 0.25
    duplicate_iou: float = 0.90
    allow_track_continuity: bool = False
    continuity_embedding_threshold: float = 0.92
    continuity_max_distance_scene: float = 0.35


@dataclass
class EvidenceCfg:
    jpeg_quality: int = 90
    draw_masks: bool = False


@dataclass
class ApiCfg:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class QueryCfg:
    default_window_minutes: int = 60


@dataclass
class EchoConfig:
    paths: PathsCfg = field(default_factory=PathsCfg)
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    segmentation: SegmentationCfg = field(default_factory=SegmentationCfg)
    embedder: EmbedderCfg = field(default_factory=EmbedderCfg)
    tracker: TrackerCfg = field(default_factory=TrackerCfg)
    alignment: AlignmentCfg = field(default_factory=AlignmentCfg)
    diff: DiffCfg = field(default_factory=DiffCfg)
    evidence: EvidenceCfg = field(default_factory=EvidenceCfg)
    api: ApiCfg = field(default_factory=ApiCfg)
    query: QueryCfg = field(default_factory=QueryCfg)
    root: Path = field(default=REPO_ROOT, repr=False, compare=False)

    # ---------------------------------------------------------------- paths
    def path(self, relative: str | os.PathLike[str]) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else (self.root / p)

    @property
    def data_dir(self) -> Path:
        return self.path(self.paths.data_dir)

    @property
    def snapshots_dir(self) -> Path:
        return self.path(self.paths.snapshots_dir)

    @property
    def masks_dir(self) -> Path:
        return self.path(self.paths.masks_dir)

    @property
    def evidence_dir(self) -> Path:
        return self.path(self.paths.evidence_dir)

    @property
    def db_path(self) -> Path:
        return self.path(self.paths.db_path)

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.snapshots_dir, self.masks_dir, self.evidence_dir):
            p.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> "EchoConfig":
        cfg_path = Path(
            path or os.environ.get("ECHOFRAME_CONFIG") or DEFAULT_CONFIG
        ).expanduser().resolve()
        raw: dict[str, Any] = {}
        if cfg_path.exists():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = cls._from_dict(raw)
        cfg.root = cfg_path.parent
        return cfg

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> "EchoConfig":
        cfg = cls()
        for section in fields(cls):
            if section.name == "root":
                continue
            value = raw.get(section.name)
            if not isinstance(value, dict):
                continue
            target = getattr(cfg, section.name)
            known = {f.name for f in fields(target)}
            for key, val in value.items():
                if key in known:
                    setattr(target, key, val)
        return cfg


_cached: EchoConfig | None = None


def get_config(reload: bool = False, path: str | os.PathLike[str] | None = None) -> EchoConfig:
    global _cached
    if _cached is None or reload or path is not None:
        _cached = EchoConfig.load(path)
    return _cached
