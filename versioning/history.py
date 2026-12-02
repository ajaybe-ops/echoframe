"""SQLite history for ECHOFRAME.

The schema is the contract from the spec; helpers here are intentionally thin so
that API, dashboard, tests and the diff engine all persist through one path.

Conventions
-----------
* timestamps are ISO-8601 UTC strings (``2026-12-01T10:00:00+00:00``)
* bbox / scene_xy / delta / homography are JSON text, embeddings are float32 BLOBs
* every writer opens its own connection; sqlite is configured with WAL so the
  Streamlit dashboard can read while capture writes
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  frame_path TEXT NOT NULL,
  homography_ref TEXT,
  lighting_tag TEXT
);

CREATE TABLE IF NOT EXISTS objects (
  id INTEGER PRIMARY KEY,
  snapshot_id INTEGER REFERENCES snapshots(id),
  track_id INTEGER,
  label TEXT,
  bbox TEXT,
  mask_path TEXT,
  embedding BLOB,
  scene_xy TEXT
);

CREATE TABLE IF NOT EXISTS changes (
  id INTEGER PRIMARY KEY,
  from_snapshot INTEGER,
  to_snapshot INTEGER,
  change_type TEXT CHECK(change_type IN ('added','removed','moved')),
  object_label TEXT,
  track_id INTEGER,
  delta TEXT,
  confidence REAL,
  evidence_frame TEXT
);
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_objects_snapshot ON objects(snapshot_id);
CREATE INDEX IF NOT EXISTS idx_objects_track ON objects(track_id);
CREATE INDEX IF NOT EXISTS idx_changes_pair ON changes(from_snapshot, to_snapshot);
CREATE INDEX IF NOT EXISTS idx_changes_ts ON changes(to_snapshot);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots(ts);
"""


# --------------------------------------------------------------------- time
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime | str | None = None) -> str:
    if dt is None:
        dt = utc_now()
    if isinstance(dt, str):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_iso(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# ------------------------------------------------------------------ encoding
def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def loads(value: str | None, default: Any = None) -> Any:
    if value is None or value == "":
        return default
    return json.loads(value)


def embedding_to_blob(embedding: np.ndarray | Sequence[float] | None) -> bytes | None:
    if embedding is None:
        return None
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def blob_to_embedding(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


# ------------------------------------------------------------------- schema
def connect(db_path: str | Path, create: bool = True) -> sqlite3.Connection:
    path = Path(db_path)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db(db_path: str | Path) -> Path:
    path = Path(db_path)
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.executescript(INDEXES)
        conn.commit()
    return path


@contextmanager
def session(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    conn = connect(db_path, create=True)
    try:
        init_db(db_path)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ------------------------------------------------------------------ writers
def insert_snapshot(
    conn: sqlite3.Connection,
    ts: str,
    frame_path: str | Path,
    homography_ref: np.ndarray | str | None = None,
    lighting_tag: str | None = None,
) -> int:
    if isinstance(homography_ref, np.ndarray):
        homography_ref = dumps(np.asarray(homography_ref, dtype=float).tolist())
    cur = conn.execute(
        "INSERT INTO snapshots (ts, frame_path, homography_ref, lighting_tag) VALUES (?,?,?,?)",
        (to_iso(ts), str(frame_path), homography_ref, lighting_tag),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_object(
    conn: sqlite3.Connection,
    snapshot_id: int,
    label: str,
    bbox: Sequence[float],
    *,
    track_id: int | None = None,
    mask_path: str | Path | None = None,
    embedding: np.ndarray | Sequence[float] | None = None,
    scene_xy: Sequence[float] | None = None,
) -> int:
    cur = conn.execute(
        """INSERT INTO objects
           (snapshot_id, track_id, label, bbox, mask_path, embedding, scene_xy)
           VALUES (?,?,?,?,?,?,?)""",
        (
            snapshot_id,
            track_id,
            label,
            dumps([float(v) for v in bbox]),
            str(mask_path) if mask_path else None,
            embedding_to_blob(embedding),
            dumps([float(v) for v in scene_xy]) if scene_xy is not None else None,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def insert_change(
    conn: sqlite3.Connection,
    from_snapshot: int,
    to_snapshot: int,
    change_type: str,
    object_label: str,
    *,
    track_id: int | None = None,
    delta: dict[str, Any] | str | None = None,
    confidence: float = 0.0,
    evidence_frame: str | Path | None = None,
) -> int:
    if change_type not in {"added", "removed", "moved"}:
        raise ValueError(f"invalid change_type: {change_type}")
    if isinstance(delta, dict):
        delta = dumps(delta)
    cur = conn.execute(
        """INSERT INTO changes
           (from_snapshot, to_snapshot, change_type, object_label, track_id,
            delta, confidence, evidence_frame)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            from_snapshot,
            to_snapshot,
            change_type,
            object_label,
            track_id,
            delta,
            float(confidence),
            str(evidence_frame) if evidence_frame else None,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def replace_changes(conn: sqlite3.Connection, from_snapshot: int, to_snapshot: int) -> None:
    conn.execute(
        "DELETE FROM changes WHERE from_snapshot=? AND to_snapshot=?",
        (from_snapshot, to_snapshot),
    )
    conn.commit()


# ------------------------------------------------------------------ readers
def _row_to_snapshot(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["homography_ref"] = loads(data.get("homography_ref"), None)
    return data


def _row_to_object(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["bbox"] = loads(data.get("bbox"), [])
    data["scene_xy"] = loads(data.get("scene_xy"), None)
    data["embedding"] = blob_to_embedding(data.get("embedding"))
    return data


def _row_to_change(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["delta"] = loads(data.get("delta"), {})
    return data


def get_snapshot(conn: sqlite3.Connection, snapshot_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM snapshots WHERE id=?", (snapshot_id,)).fetchone()
    return _row_to_snapshot(row) if row else None


def get_objects(conn: sqlite3.Connection, snapshot_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM objects WHERE snapshot_id=? ORDER BY id", (snapshot_id,)
    ).fetchall()
    return [_row_to_object(r) for r in rows]


def get_snapshot_with_objects(conn: sqlite3.Connection, snapshot_id: int) -> dict[str, Any] | None:
    snap = get_snapshot(conn, snapshot_id)
    if snap is None:
        return None
    snap["objects"] = get_objects(conn, snapshot_id)
    return snap


def list_snapshots(conn: sqlite3.Connection, limit: int = 500) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT s.*, COUNT(o.id) AS object_count
           FROM snapshots s LEFT JOIN objects o ON o.snapshot_id = s.id
           GROUP BY s.id ORDER BY s.ts ASC, s.id ASC LIMIT ?""",
        (limit,),
    ).fetchall()
    out = []
    for row in rows:
        data = _row_to_snapshot(row)
        data.setdefault("object_count", 0)
        out.append(data)
    return out


def latest_snapshot(conn: sqlite3.Connection, before_id: int | None = None) -> dict[str, Any] | None:
    if before_id is None:
        row = conn.execute("SELECT * FROM snapshots ORDER BY ts DESC, id DESC LIMIT 1").fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM snapshots WHERE id < ? ORDER BY id DESC LIMIT 1", (before_id,)
        ).fetchone()
    return _row_to_snapshot(row) if row else None


def get_changes(
    conn: sqlite3.Connection, from_snapshot: int, to_snapshot: int
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT * FROM changes WHERE from_snapshot=? AND to_snapshot=?
           ORDER BY id""",
        (from_snapshot, to_snapshot),
    ).fetchall()
    return [_row_to_change(r) for r in rows]


def get_change(conn: sqlite3.Connection, change_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM changes WHERE id=?", (change_id,)).fetchone()
    return _row_to_change(row) if row else None


def query_changes(
    conn: sqlite3.Connection,
    *,
    since: str | datetime | None = None,
    until: str | datetime | None = None,
    label: str | None = None,
    change_type: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if since is not None:
        clauses.append("s.ts >= ?")
        params.append(to_iso(since))
    if until is not None:
        clauses.append("s.ts <= ?")
        params.append(to_iso(until))
    if label:
        clauses.append("LOWER(c.object_label) LIKE ?")
        params.append(f"%{label.lower()}%")
    if change_type:
        clauses.append("c.change_type = ?")
        params.append(change_type)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"""SELECT c.*, s.ts AS to_ts
            FROM changes c JOIN snapshots s ON s.id = c.to_snapshot
            {where}
            ORDER BY s.ts DESC, c.id DESC LIMIT ?""",
        (*params, limit),
    ).fetchall()
    return [_row_to_change(r) for r in rows]


def count_changes(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) FROM changes").fetchone()[0])


def insert_many_objects(conn: sqlite3.Connection, snapshot_id: int, objects: Iterable[Any]) -> list[int]:
    ids = []
    for obj in objects:
        ids.append(
            insert_object(
                conn,
                snapshot_id,
                obj.label,
                obj.bbox,
                track_id=getattr(obj, "track_id", None),
                mask_path=getattr(obj, "mask_path", None),
                embedding=getattr(obj, "embedding", None),
                scene_xy=getattr(obj, "scene_xy", None),
            )
        )
    return ids
