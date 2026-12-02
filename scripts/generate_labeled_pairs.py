"""Generate the labeled benchmark: 22 desk-scene pairs with known diffs.

Why synthetic-composite scenes?
-------------------------------
We need controlled added/removed/moved ground truth plus real lighting and
camera variation, without a physical desk in CI.  Objects are cut from the
COCO128 sample with GrabCut and composited on a procedural wooden desk; pair B
gets a different exposure/white balance, JPEG noise and a small camera warp.
Perception is *real*: YOLO11n (ONNX or Ultralytics) produces the boxes and
DINOv2 produces the embeddings, both pinned into ``detections.json``.

Run:
    python scripts/generate_labeled_pairs.py --pairs 22 --seed 7
    python scripts/generate_labeled_pairs.py --live   # force model inference

The generated dataset is deterministic for a given seed and model export.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DetectorCfg, EchoConfig, EmbedderCfg, get_config  # noqa: E402
from perception.detector import Detection, YOLODetector  # noqa: E402
from perception.embedder import build_embedder  # noqa: E402
from perception.onnx_backends import COCO_NAMES  # noqa: E402
from spatial.alignment import warp_points  # noqa: E402
from spatial.scene_graph import bbox_center, direction_name, scene_xy  # noqa: E402
from versioning.snapshots import lighting_tag  # noqa: E402

log = logging.getLogger("generate")

W, H = 960, 640
DESK_TOP = 96
LABELS = [
    "laptop", "cup", "book", "bottle", "vase", "bowl", "banana",
    "scissors", "cell phone", "backpack", "remote", "keyboard", "mouse",
    "apple", "orange",
]
CHANGE_TYPES = ["added", "removed", "moved"]


@dataclass
class Crop:
    label: str
    image: np.ndarray
    alpha: np.ndarray
    source: str


@dataclass
class SceneObject:
    label: str
    crop: Crop
    bbox: tuple[float, float, float, float]


# --------------------------------------------------------------------- crops
def extract_crops(root: Path) -> dict[str, list[Crop]]:
    label_dir = root / "labels" / "train2017"
    image_dir = root / "images" / "train2017"
    crops: dict[str, list[Crop]] = {label: [] for label in LABELS}
    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = image_dir / f"{label_path.stem}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cid = int(parts[0])
            label = COCO_NAMES[cid] if 0 <= cid < len(COCO_NAMES) else None
            if label not in crops:
                continue
            cx, cy, bw, bh = map(float, parts[1:])
            area = bw * bh
            if area < 0.012 or area > 0.55:
                continue
            box = (
                (cx - bw / 2) * w,
                (cy - bh / 2) * h,
                (cx + bw / 2) * w,
                (cy + bh / 2) * h,
            )
            got = _grabcut_crop(image, box)
            if got is None:
                continue
            crop, alpha = got
            if crop.shape[0] < 36 or crop.shape[1] < 36:
                continue
            crops[label].append(Crop(label, crop, alpha, label_path.stem))
    return {label: items for label, items in crops.items() if items}


def _grabcut_crop(image: np.ndarray, box: Iterable[float], margin: float = 0.08) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1i = int(max(0, x1 - margin * bw))
    y1i = int(max(0, y1 - margin * bh))
    x2i = int(min(w, x2 + margin * bw))
    y2i = int(min(h, y2 + margin * bh))
    if x2i - x1i < 24 or y2i - y1i < 24:
        return None
    crop = image[y1i:y2i, x1i:x2i].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    rect = (2, 2, crop.shape[1] - 3, crop.shape[0] - 3)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    frac = float((alpha > 0).mean())
    if frac < 0.12 or frac > 0.96:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), 8)
    if n < 2:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    alpha = np.where(labels == idx, 255, 0).astype(np.uint8)
    ys, xs = np.where(alpha > 0)
    if len(xs) < 30:
        return None
    ax1, ax2 = int(xs.min()), int(xs.max()) + 1
    ay1, ay2 = int(ys.min()), int(ys.max()) + 1
    crop = crop[ay1:ay2, ax1:ax2]
    alpha = alpha[ay1:ay2, ax1:ax2]
    if crop.shape[0] < 30 or crop.shape[1] < 30:
        return None
    return crop, alpha


# ------------------------------------------------------------------ rendering
def desk_background(rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.zeros((H, W, 3), np.float32)
    base[:] = (46 + rng.integers(-6, 7), 74 + rng.integers(-6, 7), 112 + rng.integers(-8, 9))
    grain = (
        np.sin(xx * (0.055 + rng.uniform(-0.008, 0.008)) + np.sin(yy * 0.012) * 2.4)
        + 0.7 * np.sin(xx * 0.014 + yy * 0.003)
    ) * rng.uniform(5.0, 8.5)
    noise = rng.normal(0, 3.2, (H, W)).astype(np.float32)
    base[:, :, 0] += grain + noise
    base[:, :, 1] += grain * 0.62 + noise * 0.5
    base[:, :, 2] += grain * 0.34
    # wall band with a subtle baseboard
    base[:DESK_TOP, :, :] = np.array([74, 76, 80], np.float32) + rng.normal(0, 4, (DESK_TOP, W, 1))
    base[DESK_TOP - 5 : DESK_TOP + 2, :, :] *= 0.62
    vignette = np.clip(
        1.0 - 0.33 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2),
        0.55,
        1.0,
    )
    base *= vignette[:, :, None]
    image = np.clip(base, 0, 255).astype(np.uint8)
    _draw_fiducials(image)
    return image


def _draw_fiducials(image: np.ndarray) -> None:
    """Static calibration stickers give ORB unambiguous anchors.

    A fixed webcam scene still has textureless regions; without anchors a moved
    object can dominate RANSAC.  These markers are part of the desk, not the
    object inventory, and are ignored by the benchmark's pinned detections.
    """
    cell = 13
    for ox, oy in [(18, 18), (W - 5 * cell - 18, 18), (18, H - 5 * cell - 18), (W - 5 * cell - 18, H - 5 * cell - 18)]:
        cv2.rectangle(image, (ox - 4, oy - 4), (ox + 5 * cell + 4, oy + 5 * cell + 4), (28, 28, 28), -1)
        for gy in range(5):
            for gx in range(5):
                color = (245, 245, 245) if (gx + gy) % 2 == 0 else (22, 22, 22)
                cv2.rectangle(
                    image,
                    (ox + gx * cell, oy + gy * cell),
                    (ox + (gx + 1) * cell - 1, oy + (gy + 1) * cell - 1),
                    color,
                    -1,
                )
    # A high-contrast tape strip with irregular blocks, fixed across snapshots.
    for i in range(24):
        x = 120 + i * 30
        shade = (30 + (i * 37) % 200, 30 + (i * 71) % 200, 30 + (i * 113) % 200)
        cv2.rectangle(image, (x, DESK_TOP - 12), (x + 22, DESK_TOP - 3), shade, -1)
    cv2.putText(
        image, "ECHOFRAME DESK 01", (W // 2 - 135, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA
    )


def _fit_size(crop: Crop, max_w: float, max_h: float) -> tuple[int, int]:
    ch, cw = crop.image.shape[:2]
    scale = min(max_w / cw, max_h / ch)
    return max(24, int(round(cw * scale))), max(24, int(round(ch * scale)))


def paste(canvas: np.ndarray, crop: Crop, bbox: tuple[float, float, float, float], rng: np.random.Generator) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(canvas.shape[1], x2), min(canvas.shape[0], y2)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return
    cw, ch = x2 - x1, y2 - y1
    img = cv2.resize(crop.image, (cw, ch), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(crop.alpha, (cw, ch), interpolation=cv2.INTER_NEAREST)
    # local tone harmonisation
    gain = float(rng.uniform(0.88, 1.08))
    tint = rng.uniform(-6, 6, size=3).astype(np.float32)
    img = np.clip(img.astype(np.float32) * gain + tint, 0, 255).astype(np.uint8)

    shadow = np.zeros((H, W), np.uint8)
    ox, oy = int(rng.integers(8, 15)), int(rng.integers(9, 17))
    sx1, sy1 = max(0, x1 + ox), max(0, y1 + oy)
    sx2, sy2 = min(W, x2 + ox), min(H, y2 + oy)
    if sx2 > sx1 and sy2 > sy1:
        ax1, ay1 = sx1 - (x1 + ox), sy1 - (y1 + oy)
        shadow[sy1:sy2, sx1:sx2] = alpha[ay1 : ay1 + (sy2 - sy1), ax1 : ax1 + (sx2 - sx1)] * 0.42
    shadow = cv2.GaussianBlur(shadow, (17, 17), 0)
    canvas[:] = np.clip(canvas.astype(np.int16) - shadow[:, :, None] // 2, 0, 255).astype(np.uint8)

    roi = canvas[y1:y2, x1:x2]
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    roi[:] = (roi.astype(np.float32) * (1 - a) + img.astype(np.float32) * a).astype(np.uint8)


def overlap(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = (ax2 - ax1) * (ay2 - ay1)
    bb = (bx2 - bx1) * (by2 - by1)
    return inter / max(1.0, aa + bb - inter)


def place(
    canvas: np.ndarray,
    crop: Crop,
    rng: np.random.Generator,
    occupied: list[tuple[float, float, float, float]],
    *,
    max_w: float = 235,
    max_h: float = 215,
    attempts: int = 120,
) -> tuple[float, float, float, float] | None:
    for _ in range(attempts):
        cw, ch = _fit_size(crop, max_w * rng.uniform(0.7, 1.0), max_h * rng.uniform(0.7, 1.0))
        x1 = float(rng.integers(30, max(31, W - cw - 30)))
        y1 = float(rng.integers(DESK_TOP + 18, max(DESK_TOP + 19, H - ch - 26)))
        box = (x1, y1, x1 + cw, y1 + ch)
        if all(overlap(box, other) < 0.02 for other in occupied):
            return box
    return None


def camera_warp(image: np.ndarray, boxes: dict[str, tuple[float, float, float, float]], rng: np.random.Generator):
    angle = float(rng.uniform(-0.6, 0.6))
    scale = float(rng.uniform(0.995, 1.008))
    tx = float(rng.uniform(-9, 9))
    ty = float(rng.uniform(-7, 7))
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    warped = cv2.warpAffine(
        image, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    out = {}
    for label, box in boxes.items():
        pts = np.array(
            [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
            dtype=np.float32,
        )
        mapped = warp_points(np.vstack([M, [0, 0, 1]]), pts)
        out[label] = (
            float(mapped[:, 0].min()),
            float(mapped[:, 1].min()),
            float(mapped[:, 0].max()),
            float(mapped[:, 1].max()),
        )
    return warped, out


def relight(image: np.ndarray, rng: np.random.Generator, *, strong: bool = True) -> np.ndarray:
    gamma = float(rng.uniform(0.80, 1.24) if strong else rng.uniform(0.94, 1.06))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    out = cv2.LUT(image, lut).astype(np.float32)
    out *= rng.uniform(0.92, 1.10)
    out[:, :, 0] *= rng.uniform(0.94, 1.08)  # blue
    out[:, :, 2] *= rng.uniform(0.94, 1.08)  # red
    out += rng.uniform(-6, 6)
    out += rng.normal(0, 2.2, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    quality = int(rng.integers(78, 94))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


# ------------------------------------------------------------------- pair build
def build_pair(
    crops: dict[str, list[Crop]],
    detector: YOLODetector,
    embedder,
    rng: np.random.Generator,
    pair_index: int,
    attempt: int = 0,
) -> dict[str, Any] | None:
    available = sorted(crops.keys())
    if len(available) < 4:
        raise RuntimeError("not enough extracted object crops")
    inventory_labels = list(rng.choice(available, size=min(4, len(available)), replace=False))
    background = desk_background(rng)

    objects: list[SceneObject] = []
    occupied: list[tuple[float, float, float, float]] = []
    for label in inventory_labels:
        crop = crops[label][int(rng.integers(0, len(crops[label])))]
        box = place(background, crop, rng, occupied)
        if box is None:
            return None
        occupied.append(box)
        objects.append(SceneObject(label, crop, box))

    base_objects = list(objects)

    # choose 1-2 changes (occasionally 3)
    n_changes = 3 if rng.random() < 0.18 else (2 if rng.random() < 0.62 else 1)
    if pair_index % 11 == 10:
        n_changes = 0  # negative lighting-only pair
    change_specs: list[dict[str, Any]] = []
    changed_labels: set[str] = set()

    # Prefer one of each type across the dataset by cycling a shuffled bag.
    bag = ["added", "removed", "moved"]
    rng.shuffle(bag)
    for i in range(n_changes):
        ctype = bag[i % len(bag)]
        if ctype == "moved":
            candidates = [o for o in objects if o.label not in changed_labels]
            rng.shuffle(candidates)
            placed = False
            for obj in candidates:
                w = obj.bbox[2] - obj.bbox[0]
                h = obj.bbox[3] - obj.bbox[1]
                max_shift = min(52.0, 0.38 * min(w, h))
                if max_shift < 33.0:
                    continue
                for _ in range(20):
                    angle = rng.uniform(0, 2 * np.pi)
                    dist = rng.uniform(33, max_shift)
                    dx, dy = np.cos(angle) * dist, np.sin(angle) * dist
                    new_box = (
                        obj.bbox[0] + dx,
                        obj.bbox[1] + dy,
                        obj.bbox[2] + dx,
                        obj.bbox[3] + dy,
                    )
                    if new_box[0] < 20 or new_box[1] < DESK_TOP + 10 or new_box[2] > W - 20 or new_box[3] > H - 18:
                        continue
                    if overlap(obj.bbox, new_box) < 0.38:
                        continue
                    others = [o for o in objects if o is not obj]
                    if any(overlap(new_box, o.bbox) > 0.02 for o in others):
                        continue
                    change_specs.append(
                        {"type": "moved", "label": obj.label, "from_bbox": obj.bbox, "to_bbox": new_box}
                    )
                    changed_labels.add(obj.label)
                    obj.bbox = new_box
                    placed = True
                    break
                if placed:
                    break
        elif ctype == "removed":
            candidates = [o for o in objects if o.label not in changed_labels]
            if candidates:
                obj = candidates[int(rng.integers(0, len(candidates)))]
                change_specs.append({"type": "removed", "label": obj.label, "from_bbox": obj.bbox})
                changed_labels.add(obj.label)
                objects = [o for o in objects if o is not obj]
        else:  # added
            free = [label for label in available if label not in inventory_labels and label not in changed_labels]
            if not free:
                continue
            label = free[int(rng.integers(0, len(free)))]
            crop = crops[label][int(rng.integers(0, len(crops[label])))]
            box = place(background, crop, rng, [o.bbox for o in objects])
            if box is None:
                continue
            new_obj = SceneObject(label, crop, box)
            change_specs.append({"type": "added", "label": label, "to_bbox": box})
            objects.append(new_obj)
            changed_labels.add(label)

    if not change_specs and pair_index % 11 != 10:
        return None

    # Render A from the base inventory (with original positions), B from the final state.
    final_objects = list(objects)
    added_labels = {c["label"] for c in change_specs if c["type"] == "added"}
    moved_from = {
        c["label"]: tuple(c["from_bbox"]) for c in change_specs if c["type"] == "moved"
    }
    a_objects = [
        SceneObject(o.label, o.crop, moved_from.get(o.label, o.bbox))
        for o in base_objects
        if o.label not in added_labels
    ]

    a_canvas = background.copy()
    # render in a deterministic order
    for obj in a_objects:
        paste(a_canvas, obj.crop, obj.bbox, rng)
    b_canvas = background.copy()
    for obj in final_objects:
        paste(b_canvas, obj.crop, obj.bbox, rng)

    a_canvas = relight(a_canvas, rng, strong=False)
    b_canvas = relight(b_canvas, rng, strong=True)

    a_boxes = {o.label: tuple(float(v) for v in o.bbox) for o in a_objects}
    b_boxes = {o.label: tuple(float(v) for v in o.bbox) for o in final_objects}

    b_canvas, b_boxes_warped = camera_warp(b_canvas, b_boxes, rng)
    # camera warp A too, very slightly, so alignment is exercised on both sides
    a_canvas, a_boxes_warped = camera_warp(a_canvas, a_boxes, rng)

    a_dets = _pinned_detections(a_canvas, a_boxes_warped, detector, embedder)
    b_dets = _pinned_detections(b_canvas, b_boxes_warped, detector, embedder)
    if a_dets is None or b_dets is None:
        return None

    gt = {"added": [], "removed": [], "moved": [], "unchanged": []}
    a_labels = set(a_boxes_warped)
    b_labels = set(b_boxes_warped)
    for spec in change_specs:
        label = spec["label"]
        if spec["type"] == "added":
            box = b_boxes_warped[label]
            gt["added"].append(
                {"label": label, "bbox": [round(v, 2) for v in box], "scene_xy": _scene_xy(box)}
            )
        elif spec["type"] == "removed":
            box = a_boxes_warped[label]
            gt["removed"].append(
                {"label": label, "bbox": [round(v, 2) for v in box], "scene_xy": _scene_xy(box)}
            )
        else:
            from_box = a_boxes_warped[label]
            to_box = b_boxes_warped[label]
            dx = (to_box[0] + to_box[2]) / 2 - (from_box[0] + from_box[2]) / 2
            dy = (to_box[1] + to_box[3]) / 2 - (from_box[1] + from_box[3]) / 2
            if float(np.hypot(dx, dy)) < 31.0:
                return None
            gt["moved"].append(
                {
                    "label": label,
                    "from_bbox": [round(v, 2) for v in from_box],
                    "to_bbox": [round(v, 2) for v in to_box],
                    "distance_px": round(float(np.hypot(dx, dy)), 2),
                    "direction": direction_name(dx, dy),
                }
            )
    gt["unchanged"] = sorted((a_labels & b_labels) - changed_labels)

    meta = {
        "pair": f"pair_{pair_index:02d}",
        "width": W,
        "height": H,
        "attempt": attempt,
        "lighting_a": lighting_tag(a_canvas),
        "lighting_b": lighting_tag(b_canvas),
        "changes": len(change_specs),
        "objects_a": len(a_dets),
        "objects_b": len(b_dets),
        "detector": getattr(detector, "backend_name", "unknown"),
        "embedder": getattr(embedder, "name", "unknown"),
    }
    return {
        "a": a_canvas,
        "b": b_canvas,
        "a_dets": a_dets,
        "b_dets": b_dets,
        "gt": gt,
        "meta": meta,
    }


def validate_crops(crops: dict[str, list[Crop]], detector: YOLODetector, rng: np.random.Generator) -> dict[str, list[Crop]]:
    """Keep only crops YOLO11 reliably finds on a bare desk (2 of 3 renders)."""
    valid: dict[str, list[Crop]] = {}
    for label, items in sorted(crops.items()):
        kept: list[Crop] = []
        for crop in items:
            hits = 0
            for _ in range(3):
                bg = desk_background(rng)
                box = place(bg, crop, rng, [], max_w=260, max_h=235)
                if box is None:
                    continue
                paste(bg, crop, box, rng)
                dets = detector.detect(bg)
                if any(
                    d.label == label
                    and d.confidence >= 0.25
                    and _iou(d.bbox, box) >= 0.30
                    for d in dets
                ):
                    hits += 1
            if hits >= 2:
                kept.append(crop)
        if kept:
            valid[label] = kept
        log.info("validated %-12s %d/%d crops", label, len(kept), len(items))
    return valid


def _pinned_detections(
    frame: np.ndarray,
    boxes: dict[str, tuple[float, float, float, float]],
    detector: YOLODetector,
    embedder,
) -> list[Detection] | None:
    """Run YOLO, then pin one detection per intended object by label+IoU.

    The pinning keeps the benchmark's inventory closed: clutter that YOLO
    hallucinates on the procedural desk is discarded, while the bbox and
    confidence still come from the real detector.  A pair is rejected if any
    intended object is missed, so the benchmark never silently drops an object.
    """
    raw = detector.detect(frame)
    out: list[Detection] = []
    for label, gt_box in boxes.items():
        candidates = [d for d in raw if d.label == label and d.confidence >= 0.25]
        if not candidates:
            return None
        best = max(candidates, key=lambda d: _iou(d.bbox, gt_box))
        if _iou(best.bbox, gt_box) < 0.18:
            return None
        best.embedding = embedder.embed(frame, best.bbox)
        out.append(best)
    return out


def _iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / max(1e-9, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def _scene_xy(box: Iterable[float]) -> list[float]:
    x, y = bbox_center(box)
    return [round(x / W, 5), round(y / H, 5)]


# ----------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "labeled_pairs")
    parser.add_argument("--coco", type=Path, default=ROOT / "data" / "raw" / "coco128" / "coco128")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--live", action="store_true", help="Accepted for symmetry; inference is always live")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.out.exists() and args.force:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    if not (args.coco / "labels" / "train2017").exists():
        raise SystemExit(
            f"COCO128 not found at {args.coco}. Download: "
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
        )
    cfg = get_config()
    detector = YOLODetector(DetectorCfg(backend="auto", confidence=0.20, iou=0.5))
    detector.warmup()
    embedder = build_embedder(EmbedderCfg(backend="auto"))
    log.info("detector=%s embedder=%s", detector.backend_name, getattr(embedder, "name", "?"))

    rng = np.random.default_rng(args.seed)
    crops = extract_crops(args.coco)
    log.info("raw crops: %s", {k: len(v) for k, v in crops.items()})
    crops = validate_crops(crops, detector, rng)
    log.info("validated crops: %s", {k: len(v) for k, v in crops.items()})
    if len(crops) < 4:
        raise SystemExit("fewer than four YOLO-detectable object classes; cannot build benchmark")
    manifest_pairs = []
    for i in range(args.pairs):
        pair_dir = args.out / f"pair_{i:02d}"
        built = None
        for attempt in range(40):
            built = build_pair(crops, detector, embedder, rng, i, attempt)
            if built is not None:
                break
        if built is None:
            log.error("could not build pair %d after retries", i)
            return 1
        pair_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pair_dir / "a.jpg"), built["a"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(pair_dir / "b.jpg"), built["b"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt = built["gt"]
        gt["pair"] = f"pair_{i:02d}"
        gt["lighting"] = {
            "a": built["meta"]["lighting_a"],
            "b": built["meta"]["lighting_b"],
        }
        (pair_dir / "ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
        detections = {
            "a": [d.to_record() for d in built["a_dets"]],
            "b": [d.to_record() for d in built["b_dets"]],
            "width": W,
            "height": H,
            "meta": built["meta"],
        }
        (pair_dir / "detections.json").write_text(json.dumps(detections, indent=2), encoding="utf-8")
        manifest_pairs.append({"pair": f"pair_{i:02d}", "meta": built["meta"], "gt_counts": {k: len(v) for k, v in gt.items() if isinstance(v, list)}})
        log.info(
            "pair_%02d: %s | A=%d B=%d objects | lighting %s -> %s",
            i,
            {k: len(v) for k, v in gt.items() if isinstance(v, list)},
            len(built["a_dets"]),
            len(built["b_dets"]),
            built["meta"]["lighting_a"],
            built["meta"]["lighting_b"],
        )

    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "pairs": args.pairs,
        "detector": detector.backend_name,
        "embedder": getattr(embedder, "name", "?"),
        "frame": [W, H],
        "pairs_detail": manifest_pairs,
        "command": f"python scripts/generate_labeled_pairs.py --pairs {args.pairs} --seed {args.seed}",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("wrote %d pairs to %s", args.pairs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
