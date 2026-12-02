"""Normalized scene coordinates and a tiny spatial scene graph.

All positions are stored as ``(x, y)`` in ``[0, 1]`` relative to the snapshot
frame.  This keeps history comparable across camera resolutions and lets the
object memory talk about "left of the monitor" without depending on pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot
from typing import Any, Iterable, Sequence

BBox = Sequence[float]


def bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_wh(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return (max(0.0, x2 - x1), max(0.0, y2 - y1))


def bbox_area(bbox: BBox) -> float:
    w, h = bbox_wh(bbox)
    return w * h


def normalize_xy(xy: Sequence[float], width: int, height: int) -> tuple[float, float]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return (float(xy[0]) / width, float(xy[1]) / height)


def denormalize_xy(xy: Sequence[float], width: int, height: int) -> tuple[float, float]:
    return (float(xy[0]) * width, float(xy[1]) * height)


def scene_xy(bbox: BBox, width: int, height: int) -> tuple[float, float]:
    """Normalized centroid of a pixel bbox."""
    return normalize_xy(bbox_center(bbox), width, height)


def normalize_bbox(bbox: BBox, width: int, height: int) -> tuple[float, float, float, float]:
    return (
        float(bbox[0]) / width,
        float(bbox[1]) / height,
        float(bbox[2]) / width,
        float(bbox[3]) / height,
    )


def distance_scene(a: Sequence[float], b: Sequence[float]) -> float:
    return hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def direction_name(dx: float, dy: float, deadzone: float = 1.0) -> str:
    """Compass direction in image coordinates (y grows downwards)."""
    if abs(dx) < deadzone and abs(dy) < deadzone:
        return "stationary"
    horizontal = "right" if dx > 0 else "left"
    vertical = "down" if dy > 0 else "up"
    if abs(dx) < deadzone:
        return vertical
    if abs(dy) < deadzone:
        return horizontal
    return f"{vertical}-{horizontal}"


@dataclass
class SceneNode:
    object_id: int | None
    label: str
    bbox: list[float]
    xy: tuple[float, float]
    track_id: int | None = None
    confidence: float = 0.0
    area_frac: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "track_id": self.track_id,
            "label": self.label,
            "bbox": list(self.bbox),
            "scene_xy": list(self.xy),
            "confidence": self.confidence,
            "area_frac": self.area_frac,
        }


@dataclass
class SceneGraph:
    width: int
    height: int
    nodes: list[SceneNode] = field(default_factory=list)

    @classmethod
    def from_objects(
        cls, objects: Iterable[Any], width: int, height: int
    ) -> "SceneGraph":
        graph = cls(width=width, height=height)
        frame_area = max(1.0, float(width * height))
        for obj in objects:
            bbox = list(getattr(obj, "bbox"))
            graph.nodes.append(
                SceneNode(
                    object_id=getattr(obj, "id", None),
                    track_id=getattr(obj, "track_id", None),
                    label=getattr(obj, "label"),
                    bbox=[float(v) for v in bbox],
                    xy=scene_xy(bbox, width, height),
                    confidence=float(getattr(obj, "confidence", 0.0) or 0.0),
                    area_frac=bbox_area(bbox) / frame_area,
                )
            )
        return graph

    def nearest(self, xy: Sequence[float], label: str | None = None) -> SceneNode | None:
        candidates = [n for n in self.nodes if label is None or n.label == label]
        if not candidates:
            return None
        return min(candidates, key=lambda n: distance_scene(n.xy, xy))

    def find(self, label: str) -> list[SceneNode]:
        needle = label.lower()
        return [n for n in self.nodes if n.label.lower() == needle]

    def relations(self, node: SceneNode, max_distance: float = 0.35) -> list[dict[str, Any]]:
        """Coarse spatial relations used by the NL query layer."""
        out = []
        for other in self.nodes:
            if other is node:
                continue
            dist = distance_scene(node.xy, other.xy)
            if dist > max_distance:
                continue
            dx = other.xy[0] - node.xy[0]
            dy = other.xy[1] - node.xy[1]
            out.append(
                {
                    "label": other.label,
                    "object_id": other.object_id,
                    "direction": direction_name(dx, dy, deadzone=0.01),
                    "distance": round(dist, 4),
                }
            )
        return sorted(out, key=lambda r: r["distance"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "nodes": [n.to_dict() for n in self.nodes],
        }
