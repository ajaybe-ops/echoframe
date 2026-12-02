"""The ECHOFRAME diff engine.

Given snapshots A and B:

1. estimate H (B -> A) with ORB + RANSAC and warp B boxes into A,
2. build an IoU x DINOv2-similarity cost matrix,
3. solve a one-to-one assignment (Hungarian), keeping only pairs that pass
   *both* gates: IoU >= 0.30 and cosine >= 0.85,
4. classify unmatched B as added, unmatched A as removed, and matched pairs
   whose centroid moved by more than 25 px as moved,
5. annotate an evidence frame per change and persist change rows.

This is deliberately not a pixel diff: lighting, sensor noise and small camera
jitter are absorbed by the alignment and appearance embedding.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import EchoConfig, get_config
from perception.detector import Detection
from perception.embedder import cosine_similarity
from spatial.alignment import estimate_homography, warp_bbox, warp_points
from spatial.scene_graph import direction_name, scene_xy
from versioning import history
from versioning.snapshots import Snapshot, load_snapshot

log = logging.getLogger(__name__)

ADDED = "added"
REMOVED = "removed"
MOVED = "moved"


# --------------------------------------------------------------------- types
@dataclass
class ChangeEvent:
    change_type: str
    object_label: str
    bbox: list[float]
    confidence: float
    delta: dict[str, Any] = field(default_factory=dict)
    track_id: int | None = None
    evidence_frame: str | None = None
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "change_type": self.change_type,
            "object_label": self.object_label,
            "track_id": self.track_id,
            "bbox": list(self.bbox),
            "delta": self.delta,
            "confidence": round(float(self.confidence), 4),
            "evidence_frame": self.evidence_frame,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "ChangeEvent":
        delta = row.get("delta") or {}
        bbox = delta.get("bbox") or delta.get("to_bbox") or delta.get("from_bbox") or []
        return cls(
            id=row.get("id"),
            change_type=row["change_type"],
            object_label=row["object_label"],
            track_id=row.get("track_id"),
            bbox=bbox,
            delta=delta,
            confidence=float(row.get("confidence") or 0.0),
            evidence_frame=row.get("evidence_frame"),
        )


@dataclass
class DiffResult:
    from_snapshot: int | None
    to_snapshot: int | None
    changes: list[ChangeEvent]
    alignment: dict[str, Any]
    matched: int = 0
    unchanged: int = 0
    decision_log: list[str] = field(default_factory=list)
    cached: bool = False

    @property
    def counts(self) -> dict[str, int]:
        out = {ADDED: 0, REMOVED: 0, MOVED: 0}
        for change in self.changes:
            out[change.change_type] = out.get(change.change_type, 0) + 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_snapshot": self.from_snapshot,
            "to_snapshot": self.to_snapshot,
            "counts": self.counts,
            "matched": self.matched,
            "unchanged": self.unchanged,
            "alignment": self.alignment,
            "changes": [c.to_dict() for c in self.changes],
            "cached": self.cached,
        }


# ------------------------------------------------------------------ geometry
def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _centroid(bbox: Sequence[float]) -> tuple[float, float]:
    return ((float(bbox[0]) + float(bbox[2])) / 2.0, (float(bbox[1]) + float(bbox[3])) / 2.0)


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:  # pragma: no cover - scipy is a hard requirement
        pairs: list[tuple[int, int]] = []
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        for flat in np.argsort(cost, axis=None):
            r, c = np.unravel_index(flat, cost.shape)
            if r in used_rows or c in used_cols:
                continue
            used_rows.add(int(r))
            used_cols.add(int(c))
            pairs.append((int(r), int(c)))
        return pairs


# --------------------------------------------------------------------- diff
def diff_snapshots(
    a: Snapshot,
    b: Snapshot,
    cfg: EchoConfig | None = None,
    *,
    evidence_dir: str | Path | None = None,
    conn=None,
    persist: bool = False,
    save_evidence: bool | None = None,
    recompute_alignment: bool = True,
) -> DiffResult:
    cfg = cfg or get_config()
    dcfg = cfg.diff
    decisions: list[str] = []

    def decide(message: str, level: int = logging.INFO) -> None:
        decisions.append(message)
        log.log(level, message)

    frame_a = _safe_frame(a, "A")
    frame_b = _safe_frame(b, "B")

    if recompute_alignment and frame_a is not None and frame_b is not None:
        alignment = estimate_homography(frame_a, frame_b, cfg.alignment)
    else:
        from spatial.alignment import IDENTITY, AlignmentResult

        alignment = AlignmentResult(IDENTITY.copy(), False, "identity", reason="frames unavailable")
    H = np.asarray(alignment.homography, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        from spatial.alignment import IDENTITY

        H = IDENTITY.copy()
    decide(
        f"alignment success={alignment.success} method={alignment.method} "
        f"inliers={alignment.inliers} reason={alignment.reason}"
    )

    objs_a = [o for o in a.objects if o.confidence >= dcfg.min_confidence]
    objs_b = [o for o in b.objects if o.confidence >= dcfg.min_confidence]
    warped_b = [warp_bbox(H, o.bbox) for o in objs_b]

    n, m = len(objs_a), len(objs_b)
    cost = np.full((n, m), 1e6, dtype=np.float64)
    iou_mat = np.zeros((n, m), dtype=np.float64)
    sim_mat = np.zeros((n, m), dtype=np.float64)
    gate_mat = np.zeros((n, m), dtype=bool)
    for i, oa in enumerate(objs_a):
        for j, ob in enumerate(objs_b):
            iou = bbox_iou(oa.bbox, warped_b[j])
            sim = cosine_similarity(oa.embedding, ob.embedding)
            iou_mat[i, j], sim_mat[i, j] = iou, sim
            gate = iou >= dcfg.iou_threshold and sim >= dcfg.embedding_threshold
            gate_mat[i, j] = gate
            if gate:
                cost[i, j] = (1.0 - iou) + (1.0 - sim)
            decide(
                f"pair A[{i}] {oa.label}#{oa.track_id} <-> B[{j}] {ob.label}#{ob.track_id}: "
                f"iou={iou:.3f} cos={sim:.3f} gate={'pass' if gate else 'fail'}",
                logging.DEBUG,
            )

    pairs = [(i, j) for i, j in _hungarian(cost) if gate_mat[i, j]]
    matched_a = {i for i, _ in pairs}
    matched_b = {j for _, j in pairs}
    log.info("matched %d of %d A / %d B objects", len(pairs), n, m)

    changes: list[ChangeEvent] = []
    unchanged = 0
    for i, j in pairs:
        oa, ob = objs_a[i], objs_b[j]
        ca, cb = _centroid(oa.bbox), _centroid(warped_b[j])
        dx, dy = cb[0] - ca[0], cb[1] - ca[1]
        distance = float(np.hypot(dx, dy))
        iou, sim = float(iou_mat[i, j]), float(sim_mat[i, j])
        if distance > dcfg.move_threshold_px:
            width_a = a.width or (frame_a.shape[1] if frame_a is not None else 1)
            height_a = a.height or (frame_a.shape[0] if frame_a is not None else 1)
            from_xy = scene_xy(oa.bbox, width_a, height_a)
            to_xy = scene_xy(warped_b[j], width_a, height_a)
            delta = {
                "bbox": [float(v) for v in ob.bbox],
                "from_bbox": [float(v) for v in oa.bbox],
                "to_bbox": [float(v) for v in warped_b[j]],
                "dx_px": round(dx, 2),
                "dy_px": round(dy, 2),
                "distance_px": round(distance, 2),
                "direction": direction_name(dx, dy),
                "from_scene_xy": [round(from_xy[0], 5), round(from_xy[1], 5)],
                "to_scene_xy": [round(to_xy[0], 5), round(to_xy[1], 5)],
                "iou": round(iou, 4),
                "embedding_similarity": round(sim, 4),
                "match_rule": "iou+embedding",
                "frame": "B",
            }
            event = ChangeEvent(
                change_type=MOVED,
                object_label=ob.label,
                track_id=ob.track_id if ob.track_id is not None else oa.track_id,
                bbox=[float(v) for v in ob.bbox],
                confidence=float(min(oa.confidence, ob.confidence)),
                delta=delta,
            )
            changes.append(event)
            decide(
                f"MOVED {ob.label}#{event.track_id} by {distance:.1f}px "
                f"({direction_name(dx, dy)}) iou={iou:.2f} cos={sim:.2f}"
            )
        else:
            unchanged += 1
            decide(
                f"UNCHANGED {oa.label}#{oa.track_id} (d={distance:.1f}px iou={iou:.2f} cos={sim:.2f})"
            )

    width_b = b.width or (frame_b.shape[1] if frame_b is not None else 1)
    height_b = b.height or (frame_b.shape[0] if frame_b is not None else 1)
    for j, ob in enumerate(objs_b):
        if j in matched_b:
            continue
        delta = {
            "bbox": [float(v) for v in ob.bbox],
            "scene_xy": [round(v, 5) for v in scene_xy(ob.bbox, width_b, height_b)],
            "frame": "B",
        }
        changes.append(
            ChangeEvent(
                change_type=ADDED,
                object_label=ob.label,
                track_id=ob.track_id,
                bbox=[float(v) for v in ob.bbox],
                confidence=float(ob.confidence),
                delta=delta,
            )
        )
        decide(f"ADDED {ob.label}#{ob.track_id} conf={ob.confidence:.2f}")

    width_a = a.width or (frame_a.shape[1] if frame_a is not None else 1)
    height_a = a.height or (frame_a.shape[0] if frame_a is not None else 1)
    for i, oa in enumerate(objs_a):
        if i in matched_a:
            continue
        delta = {
            "bbox": [float(v) for v in oa.bbox],
            "scene_xy": [round(v, 5) for v in scene_xy(oa.bbox, width_a, height_a)],
            "frame": "A",
        }
        changes.append(
            ChangeEvent(
                change_type=REMOVED,
                object_label=oa.label,
                track_id=oa.track_id,
                bbox=[float(v) for v in oa.bbox],
                confidence=float(oa.confidence),
                delta=delta,
            )
        )
        decide(f"REMOVED {oa.label}#{oa.track_id} conf={oa.confidence:.2f}")

    if save_evidence is None:
        save_evidence = evidence_dir is not None
    if save_evidence and evidence_dir is not None:
        target = Path(evidence_dir)
        target.mkdir(parents=True, exist_ok=True)
        for event in changes:
            event.evidence_frame = _write_evidence(
                event,
                frame_a,
                frame_b,
                H,
                cfg,
                target,
                from_id=a.id,
                to_id=b.id,
            )

    result = DiffResult(
        from_snapshot=a.id,
        to_snapshot=b.id,
        changes=changes,
        alignment=alignment.to_dict(),
        matched=len(pairs),
        unchanged=unchanged,
        decision_log=decisions,
    )

    if persist and conn is not None and a.id is not None and b.id is not None:
        _persist(conn, result)
    log.info(
        "diff %s->%s: added=%d removed=%d moved=%d unchanged=%d",
        a.id,
        b.id,
        result.counts[ADDED],
        result.counts[REMOVED],
        result.counts[MOVED],
        unchanged,
    )
    return result


def diff_from_db(
    conn,
    from_snapshot: int,
    to_snapshot: int,
    cfg: EchoConfig | None = None,
    *,
    persist: bool = True,
    recompute: bool = False,
    save_evidence: bool = True,
) -> DiffResult:
    cfg = cfg or get_config()
    if not recompute:
        rows = history.get_changes(conn, from_snapshot, to_snapshot)
        if rows:
            events = [ChangeEvent.from_row(r) for r in rows]
            return DiffResult(
                from_snapshot=from_snapshot,
                to_snapshot=to_snapshot,
                changes=events,
                alignment={"cached": True},
                matched=0,
                cached=True,
            )
    a = load_snapshot(conn, from_snapshot)
    b = load_snapshot(conn, to_snapshot)
    if a is None or b is None:
        raise KeyError(f"snapshot pair not found: {from_snapshot}, {to_snapshot}")
    return diff_snapshots(
        a,
        b,
        cfg,
        evidence_dir=cfg.evidence_dir if save_evidence else None,
        conn=conn,
        persist=persist,
        save_evidence=save_evidence,
    )


# ------------------------------------------------------------------ evidence
COLORS = {
    ADDED: (60, 180, 75),      # green (BGR)
    REMOVED: (40, 40, 220),    # red
    MOVED: (0, 200, 255),      # yellow/orange
}


def _safe_frame(snapshot: Snapshot, name: str) -> np.ndarray | None:
    try:
        return snapshot.load_frame()
    except Exception as exc:
        log.warning("could not load frame %s for snapshot %s: %s", name, snapshot.id, exc)
        return None


def _draw_label(frame: np.ndarray, bbox: Sequence[float], text: str, color: tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    ty = max(th + 6, y1 - 6)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + baseline - 2), color, -1)
    cv2.putText(
        frame, text, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )


def _write_evidence(
    event: ChangeEvent,
    frame_a: np.ndarray | None,
    frame_b: np.ndarray | None,
    H: np.ndarray,
    cfg: EchoConfig,
    evidence_dir: Path,
    *,
    from_id: int | None,
    to_id: int | None,
) -> str | None:
    color = COLORS[event.change_type]
    if event.change_type == REMOVED:
        base = frame_a
        caption = f"REMOVED {event.object_label} (snapshot A)"
    else:
        base = frame_b
        caption = f"{event.change_type.upper()} {event.object_label} (snapshot B)"
    if base is None:
        return None
    canvas = base.copy()

    if event.change_type == MOVED:
        old_bbox = event.delta.get("from_bbox", event.bbox)
        try:
            H_inv = np.linalg.inv(H)
            old_in_b = warp_bbox(H_inv, old_bbox)
            _draw_label(canvas, old_in_b, f"was {event.object_label}", (150, 150, 150), 1)
            old_c, new_c = _centroid(old_in_b), _centroid(event.bbox)
            cv2.arrowedLine(
                canvas,
                (int(old_c[0]), int(old_c[1])),
                (int(new_c[0]), int(new_c[1])),
                color,
                2,
                tipLength=0.15,
            )
        except np.linalg.LinAlgError:
            pass
    _draw_label(canvas, event.bbox, event.object_label, color, 3)

    banner = f"ECHOFRAME {event.change_type.upper()} | {caption} | snapshots {from_id}->{to_id}"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(canvas, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

    name = f"{event.change_type}_{_slug(event.object_label)}_{uuid.uuid4().hex[:10]}.jpg"
    path = evidence_dir / name
    quality = int(cfg.evidence.jpeg_quality)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        log.warning("failed to write evidence frame %s", path)
        return None
    event.delta["evidence_frame"] = str(path)
    return str(path)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower())[:40]


def _persist(conn, result: DiffResult) -> None:
    if result.from_snapshot is None or result.to_snapshot is None:
        return
    history.replace_changes(conn, result.from_snapshot, result.to_snapshot)
    for event in result.changes:
        event.id = history.insert_change(
            conn,
            result.from_snapshot,
            result.to_snapshot,
            event.change_type,
            event.object_label,
            track_id=event.track_id,
            delta=event.delta,
            confidence=event.confidence,
            evidence_frame=event.evidence_frame,
        )
