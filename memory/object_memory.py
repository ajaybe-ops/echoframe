"""Last-known-position memory per tracked object ID.

ByteTrack IDs are session-local, so memory is keyed by the permanent
``track_id`` written into the objects table.  Positions are kept in normalized
scene coordinates, which makes the memory independent of resolution and camera
zoom.  It is intentionally the only place with "current world state" logic;
the change log remains the source of truth for history.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from perception.detector import Detection
from spatial.scene_graph import distance_scene
from versioning import history
from versioning.snapshots import Snapshot


@dataclass
class MemoryEntry:
    track_id: int
    label: str
    scene_xy: list[float]
    bbox: list[float]
    last_snapshot_id: int | None
    last_seen: str
    confidence: float = 0.0
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectMemory:
    entries: dict[int, MemoryEntry] = field(default_factory=dict)

    # ------------------------------------------------------------------ update
    def update_from_snapshot(self, snapshot: Snapshot) -> int:
        updated = 0
        for obj in snapshot.objects:
            if obj.track_id is None or obj.scene_xy is None:
                continue
            self.entries[int(obj.track_id)] = MemoryEntry(
                track_id=int(obj.track_id),
                label=obj.label,
                scene_xy=[float(obj.scene_xy[0]), float(obj.scene_xy[1])],
                bbox=[float(v) for v in obj.bbox],
                last_snapshot_id=snapshot.id,
                last_seen=snapshot.ts,
                confidence=float(obj.confidence),
                embedding=(
                    np.asarray(obj.embedding, dtype=np.float32).round(6).tolist()
                    if obj.embedding is not None
                    else None
                ),
            )
            updated += 1
        return updated

    def load_from_db(self, conn) -> "ObjectMemory":
        rows = conn.execute(
            """SELECT o.*, s.ts AS ts FROM objects o
               JOIN snapshots s ON s.id = o.snapshot_id
               WHERE o.track_id IS NOT NULL
               ORDER BY s.ts ASC, o.id ASC"""
        ).fetchall()
        for row in rows:
            bbox = history.loads(row["bbox"], [])
            xy = history.loads(row["scene_xy"], None)
            if xy is None and bbox:
                x1, y1, x2, y2 = bbox
                xy = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
            emb = history.blob_to_embedding(row["embedding"])
            self.entries[int(row["track_id"])] = MemoryEntry(
                track_id=int(row["track_id"]),
                label=row["label"],
                scene_xy=[float(xy[0]), float(xy[1])] if xy else [0.0, 0.0],
                bbox=[float(v) for v in bbox],
                last_snapshot_id=row["snapshot_id"],
                last_seen=row["ts"],
                confidence=float(row["confidence"] or 0.0) if "confidence" in row.keys() else 0.0,
                embedding=emb.round(6).tolist() if emb is not None else None,
            )
        return self

    # ----------------------------------------------------------------- queries
    def get(self, track_id: int) -> MemoryEntry | None:
        return self.entries.get(int(track_id))

    def find_label(self, label: str) -> list[MemoryEntry]:
        needle = label.lower()
        matches = [e for e in self.entries.values() if e.label.lower() == needle]
        if not matches:
            matches = [e for e in self.entries.values() if needle in e.label.lower()]
        return sorted(matches, key=lambda e: e.last_seen, reverse=True)

    def last_known(self, label: str) -> MemoryEntry | None:
        matches = self.find_label(label)
        return matches[0] if matches else None

    def nearest(self, label: str, scene_xy: Iterable[float]) -> MemoryEntry | None:
        matches = self.find_label(label)
        if not matches:
            return None
        return min(matches, key=lambda e: distance_scene(e.scene_xy, scene_xy))

    def recent(self, limit: int = 20) -> list[MemoryEntry]:
        return sorted(self.entries.values(), key=lambda e: e.last_seen, reverse=True)[:limit]

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {"entries": [e.to_dict() for e in self.entries.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObjectMemory":
        mem = cls()
        for rec in data.get("entries", []):
            entry = MemoryEntry(**rec)
            mem.entries[entry.track_id] = entry
        return mem

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ObjectMemory":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def update_memory(memory: ObjectMemory, snapshot: Snapshot) -> ObjectMemory:
    memory.update_from_snapshot(snapshot)
    return memory


def detections_to_memory(detections: Iterable[Detection], snapshot_id: int, ts: str) -> ObjectMemory:
    mem = ObjectMemory()
    snap = Snapshot(
        id=snapshot_id,
        ts=ts,
        frame_path="",
        objects=list(detections),
    )
    mem.update_from_snapshot(snap)
    return mem
