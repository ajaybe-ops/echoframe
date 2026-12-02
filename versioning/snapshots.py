"""Snapshot persistence: frame + detections + masks + DINOv2 embeddings.

A snapshot is the unit of visual version control.  ``SnapshotBuilder`` runs the
real perception stack (YOLO11 -> ByteTrack -> SAM 2 -> DINOv2) and stores the
result; ``load_snapshot`` rehydrates it for diffing.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import EchoConfig
from perception.detector import Detection, YOLODetector
from perception.embedder import build_embedder
from perception.segmentation import SAM2Segmenter, save_masks
from perception.tracker import ByteTrackTracker
from spatial.alignment import estimate_homography
from spatial.scene_graph import scene_xy
from versioning import history

log = logging.getLogger(__name__)


@dataclass
class Snapshot:
    id: int | None
    ts: str
    frame_path: str
    width: int = 0
    height: int = 0
    homography_ref: np.ndarray | list | None = None
    lighting_tag: str | None = None
    objects: list[Detection] = field(default_factory=list)
    frame: np.ndarray | None = field(default=None, repr=False, compare=False)

    def load_frame(self) -> np.ndarray:
        if self.frame is not None:
            return self.frame
        if not self.frame_path:
            raise FileNotFoundError("snapshot has no frame path")
        frame = cv2.imread(str(self.frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"could not read snapshot frame: {self.frame_path}")
        self.frame = frame
        if not self.width or not self.height:
            self.height, self.width = frame.shape[:2]
        return frame

    def to_dict(self, include_objects: bool = True, include_embeddings: bool = False) -> dict[str, Any]:
        data = {
            "id": self.id,
            "ts": self.ts,
            "frame_path": self.frame_path,
            "width": self.width,
            "height": self.height,
            "homography_ref": self.homography_ref,
            "lighting_tag": self.lighting_tag,
            "object_count": len(self.objects),
        }
        if include_objects:
            data["objects"] = [
                o.to_record(include_embedding=include_embeddings) for o in self.objects
            ]
        return data


# ------------------------------------------------------------------ lighting
def lighting_tag(frame: np.ndarray) -> str:
    """Cheap, deterministic tag used for history filtering and debugging."""
    small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    luma = float(lab[:, :, 0].mean())
    b_mean, r_mean = float(lab[:, :, 2].mean()), float(lab[:, :, 1].mean())
    if luma < 80:
        brightness = "dark"
    elif luma > 185:
        brightness = "bright"
    else:
        brightness = "normal"
    if b_mean - 128 > 8:
        cast = "cool"
    elif r_mean - 128 > 8:
        cast = "warm"
    else:
        cast = "neutral"
    return f"{brightness}/{cast}"


# ------------------------------------------------------------------- capture
def capture_frame(cfg: EchoConfig, index: int | None = None) -> np.ndarray:
    cam_index = cfg.capture.index if index is None else index
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {cam_index}")
    try:
        if cfg.capture.width and cfg.capture.height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.capture.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.capture.height)
        frame = None
        for _ in range(max(1, cfg.capture.warmup_frames)):
            ok, frame = cap.read()
            if not ok:
                frame = None
        if frame is None:
            raise RuntimeError("camera opened but returned no frame")
        return frame
    finally:
        cap.release()


# -------------------------------------------------------------------- build
class SnapshotBuilder:
    """Lazily loaded perception pipeline shared by the API and CLI."""

    def __init__(
        self,
        cfg: EchoConfig,
        *,
        detector: YOLODetector | None = None,
        tracker: ByteTrackTracker | None = None,
        segmenter: SAM2Segmenter | None = None,
        embedder=None,
    ) -> None:
        self.cfg = cfg
        self.detector = detector or YOLODetector(cfg.detector)
        self.tracker = tracker or ByteTrackTracker(cfg.tracker)
        self.segmenter = segmenter or SAM2Segmenter(cfg.segmentation)
        self.embedder = embedder or build_embedder(cfg.embedder)

    def perceive(self, frame: np.ndarray) -> list[Detection]:
        detections = self.detector.detect(frame)
        if self.cfg.tracker.enabled and detections:
            detections = self.tracker.update(detections, frame)
        detections = self.segmenter.segment(frame, detections)
        detections = self.embedder.embed_detections(frame, detections)
        # Drop low-confidence noise after all stages so tracking still sees it.
        detections = [d for d in detections if d.confidence >= self.cfg.diff.min_confidence]
        log.info("perceived %d objects", len(detections))
        return detections

    def capture_and_store(
        self,
        frame: np.ndarray | None = None,
        *,
        conn=None,
        ts: str | datetime | None = None,
        camera_index: int | None = None,
    ) -> Snapshot:
        if frame is None:
            frame = capture_frame(self.cfg, camera_index)
        detections = self.perceive(frame)
        return persist_snapshot(frame, detections, cfg=self.cfg, conn=conn, ts=ts)

    def warmup(self) -> None:
        self.detector.warmup()


# ------------------------------------------------------------------ persist
def persist_snapshot(
    frame: np.ndarray,
    detections: Sequence[Detection],
    *,
    cfg: EchoConfig,
    conn=None,
    ts: str | datetime | None = None,
    homography_ref: np.ndarray | None = None,
    tag: str | None = None,
    prefix: str = "snap",
) -> Snapshot:
    cfg.ensure_dirs()
    ts_iso = history.to_iso(ts)
    compact = ts_iso.replace("-", "").replace(":", "").replace("+", "_")
    uid = uuid.uuid4().hex[:8]
    frame_name = f"{prefix}_{compact}_{uid}.jpg"
    frame_path = cfg.snapshots_dir / frame_name
    if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"failed to write snapshot frame {frame_path}")

    height, width = frame.shape[:2]
    if tag is None:
        tag = lighting_tag(frame)

    owned_conn = conn is None
    if owned_conn:
        conn = history.connect(cfg.db_path)
    try:
        if conn is not None:
            history.init_db(cfg.db_path) if owned_conn else None
        if homography_ref is None and conn is not None:
            homography_ref = _homography_to_reference(frame, cfg, conn)
        snapshot_id = None
        if conn is not None:
            snapshot_id = history.insert_snapshot(
                conn,
                ts_iso,
                frame_path,
                homography_ref=homography_ref,
                lighting_tag=tag,
            )

        for det in detections:
            det.scene_xy = scene_xy(det.bbox, width, height)
        save_masks(detections, cfg.masks_dir, f"{prefix}_{compact}_{uid}")

        if conn is not None and snapshot_id is not None:
            for det in detections:
                det.id = history.insert_object(
                    conn,
                    snapshot_id,
                    det.label,
                    det.bbox,
                    track_id=det.track_id,
                    mask_path=det.mask_path,
                    embedding=det.embedding,
                    scene_xy=det.scene_xy,
                )
    finally:
        if owned_conn and conn is not None:
            conn.close()

    snap = Snapshot(
        id=snapshot_id,
        ts=ts_iso,
        frame_path=str(frame_path),
        width=width,
        height=height,
        homography_ref=homography_ref,
        lighting_tag=tag,
        objects=list(detections),
        frame=frame,
    )
    log.info("stored snapshot %s (%d objects)%s", snapshot_id, len(detections), f" at {frame_path}")
    return snap


def _homography_to_reference(frame: np.ndarray, cfg: EchoConfig, conn) -> np.ndarray:
    reference_path: str | None = cfg.paths.reference_frame
    if reference_path:
        reference_path = str(cfg.path(reference_path))
    else:
        row = conn.execute(
            "SELECT frame_path FROM snapshots ORDER BY id ASC LIMIT 1"
        ).fetchone()
        reference_path = row["frame_path"] if row else None
    if not reference_path:
        return np.eye(3, dtype=np.float64)
    reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
    if reference is None:
        return np.eye(3, dtype=np.float64)
    return estimate_homography(reference, frame, cfg.alignment).homography


# --------------------------------------------------------------------- load
def load_snapshot(conn, snapshot_id: int) -> Snapshot | None:
    row = history.get_snapshot(conn, snapshot_id)
    if row is None:
        return None
    records = history.get_objects(conn, snapshot_id)
    objects: list[Detection] = []
    for rec in records:
        det = Detection.from_record(rec)
        det.id = rec.get("id")
        objects.append(det)
    snap = Snapshot(
        id=int(row["id"]),
        ts=row["ts"],
        frame_path=row["frame_path"],
        homography_ref=row.get("homography_ref"),
        lighting_tag=row.get("lighting_tag"),
        objects=objects,
    )
    # Width/height are not duplicated in the schema; read image headers once.
    frame = cv2.imread(str(snap.frame_path), cv2.IMREAD_COLOR)
    if frame is not None:
        snap.height, snap.width = frame.shape[:2]
        snap.frame = frame
    return snap


def latest_snapshot(conn) -> Snapshot | None:
    row = history.latest_snapshot(conn)
    return load_snapshot(conn, int(row["id"])) if row else None


def snapshot_from_records(
    records: Sequence[dict[str, Any]],
    *,
    snapshot_id: int = 0,
    ts: str | None = None,
    frame_path: str = "",
    width: int = 0,
    height: int = 0,
    frame: np.ndarray | None = None,
    lighting_tag_value: str | None = None,
) -> Snapshot:
    """Build an in-memory snapshot (used by the labeled benchmark)."""
    objects = [Detection.from_record(r) for r in records]
    if width and height:
        for obj in objects:
            if obj.scene_xy is None:
                obj.scene_xy = scene_xy(obj.bbox, width, height)
    return Snapshot(
        id=snapshot_id,
        ts=ts or history.to_iso(),
        frame_path=frame_path,
        width=width,
        height=height,
        lighting_tag=lighting_tag_value,
        objects=objects,
        frame=frame,
    )
