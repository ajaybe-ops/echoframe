"""Tests for SQLite-backed NL queries and object memory."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from api.nl_query import answer_question, parse_query
from config import EchoConfig
from memory.object_memory import ObjectMemory
from perception.detector import Detection
from versioning import history
from versioning.snapshots import Snapshot


def _seed(conn, cfg: EchoConfig):
    snap_a = history.insert_snapshot(conn, "2026-01-01T11:50:00+00:00", cfg.path("data/snapshots/a.jpg"), lighting_tag="normal/cool")
    snap_b = history.insert_snapshot(conn, "2026-01-01T12:00:00+00:00", cfg.path("data/snapshots/b.jpg"), lighting_tag="dark/cool")
    history.insert_object(conn, snap_a, "laptop", (100, 100, 220, 200), track_id=1, embedding=np.ones(384, dtype=np.float32), scene_xy=(0.25, 0.35))
    history.insert_object(conn, snap_a, "cup", (400, 300, 460, 360), track_id=2, embedding=np.ones(384, dtype=np.float32), scene_xy=(0.7, 0.7))
    history.insert_object(conn, snap_b, "laptop", (160, 100, 280, 200), track_id=1, embedding=np.ones(384, dtype=np.float32), scene_xy=(0.35, 0.35))
    history.insert_change(
        conn,
        snap_a,
        snap_b,
        "moved",
        "laptop",
        track_id=1,
        delta={"direction": "right", "distance_px": 60, "from_bbox": [100, 100, 220, 200], "to_bbox": [160, 100, 280, 200]},
        confidence=0.9,
        evidence_frame=cfg.path("data/evidence/laptop.jpg"),
    )
    history.insert_change(
        conn,
        snap_a,
        snap_b,
        "removed",
        "cup",
        track_id=2,
        delta={"scene_xy": [0.7, 0.7]},
        confidence=0.8,
        evidence_frame=cfg.path("data/evidence/cup.jpg"),
    )
    return snap_a, snap_b


def test_query_intents(cfg: EchoConfig) -> None:
    conn = history.connect(cfg.db_path)
    history.init_db(cfg.db_path)
    try:
        _seed(conn, cfg)
        now = datetime(2026, 1, 1, 12, 20, tzinfo=timezone.utc)

        parsed = parse_query("did the laptop move in the last 30 minutes", now=now)
        assert parsed.intent == "moved"
        assert parsed.label == "laptop"
        assert parsed.window_minutes == 30

        answer = answer_question(conn, "did the laptop move in the last 30 minutes", now=now)
        assert answer.intent == "moved"
        assert "moved" in answer.answer.lower()
        assert answer.counts["moved"] == 1

        disappeared = answer_question(conn, "which object disappeared", now=now)
        assert disappeared.intent == "disappeared"
        assert disappeared.counts["removed"] == 1
        assert "cup" in disappeared.answer

        summary = answer_question(conn, "what changed on my desk in the last 30 minutes", now=now)
        assert summary.intent == "summary"
        assert "change" in summary.answer.lower()
        assert len(summary.changes) == 2

        where = answer_question(conn, "where is the laptop", now=now)
        assert where.intent == "where"
        assert "laptop" in where.answer.lower()
        assert "snapshot" in where.answer.lower()

        nothing = answer_question(conn, "did the bottle move", now=now)
        assert nothing.counts["moved"] == 0
        assert "no" in nothing.answer.lower()
    finally:
        conn.close()


def test_old_changes_are_outside_window(cfg: EchoConfig) -> None:
    conn = history.connect(cfg.db_path)
    history.init_db(cfg.db_path)
    try:
        _seed(conn, cfg)
        later = datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc)
        answer = answer_question(conn, "what changed in the last 30 minutes", now=later)
        assert answer.changes == []
        assert "no changes" in answer.answer.lower()
    finally:
        conn.close()


def test_object_memory_last_known(cfg: EchoConfig) -> None:
    memory = ObjectMemory()
    snap = Snapshot(
        id=1,
        ts="2026-01-01T12:00:00+00:00",
        frame_path="",
        objects=[
            Detection("laptop", (100, 100, 220, 200), 0.9, track_id=7, scene_xy=(0.25, 0.35)),
            Detection("cup", (400, 300, 460, 360), 0.8, track_id=8, scene_xy=(0.7, 0.7)),
        ],
    )
    assert memory.update_from_snapshot(snap) == 2
    entry = memory.last_known("laptop")
    assert entry is not None and entry.track_id == 7
    assert entry.scene_xy == [0.25, 0.35]

    path = cfg.path("data/memory.json")
    memory.save(path)
    restored = ObjectMemory.load(path)
    assert restored.get(8) is not None
    assert restored.last_known("cup").label == "cup"
    assert restored.nearest("cup", (0.71, 0.69)).track_id == 8
    assert restored.last_known("bottle") is None
