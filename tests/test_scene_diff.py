"""Unit tests for the core diff engine: added / removed / moved + evidence."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import EchoConfig
from tests.conftest import draw_object, make_snapshot, textured_background
from versioning import history
from versioning.scene_diff import ADDED, MOVED, REMOVED, diff_from_db, diff_snapshots
from versioning.snapshots import persist_snapshot


def _three_object_scene():
    a = textured_background(3)
    draw_object(a, (60, 60, 180, 150), (180, 70, 40), "laptop")
    draw_object(a, (300, 300, 370, 370), (40, 160, 50), "cup")
    draw_object(a, (480, 80, 570, 160), (120, 60, 20), "book")

    b = a.copy()
    draw_object(b, (95, 60, 215, 150), (180, 70, 40), "laptop")  # moved 35px right
    draw_object(b, (300, 300, 370, 370), (40, 160, 50), "cup")   # unchanged
    draw_object(b, (480, 80, 570, 160), (120, 60, 20), "book")   # unchanged
    draw_object(b, (280, 60, 340, 140), (20, 20, 20), "cell phone")  # added

    specs_a = [("laptop", (60, 60, 180, 150), 1), ("cup", (300, 300, 370, 370), 2), ("book", (480, 80, 570, 160), 3)]
    # cup is removed in B, phone is added
    specs_b = [("laptop", (95, 60, 215, 150), 1), ("book", (480, 80, 570, 160), 3), ("cell phone", (280, 60, 340, 140), 4)]
    return a, b, specs_a, specs_b


def test_added_removed_moved_and_evidence(cfg: EchoConfig, tmp_path: Path) -> None:
    a, b, specs_a, specs_b = _three_object_scene()
    snap_a = make_snapshot(a, specs_a, snapshot_id=1)
    snap_b = make_snapshot(b, specs_b, snapshot_id=2, ts="2026-01-01T00:01:00+00:00")

    result = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=tmp_path / "evidence")

    by_type = {c.change_type: c for c in result.changes}
    assert set(by_type) == {ADDED, REMOVED, MOVED}
    assert by_type[ADDED].object_label == "cell phone"
    assert by_type[REMOVED].object_label == "cup"
    assert by_type[MOVED].object_label == "laptop"
    assert 33 <= by_type[MOVED].delta["distance_px"] <= 37
    assert by_type[MOVED].delta["direction"] == "right"
    assert result.matched == 2
    assert result.unchanged == 1
    assert result.alignment["success"] is True

    for change in result.changes:
        assert change.evidence_frame is not None
        path = Path(change.evidence_frame)
        assert path.exists() and path.stat().st_size > 0
        image = cv2.imread(str(path))
        assert image is not None and image.shape[:2] == a.shape[:2]


def test_lighting_change_is_not_a_pixel_diff(cfg: EchoConfig) -> None:
    a, _, specs_a, _ = _three_object_scene()
    # Same geometry, dramatically different exposure: no change should be reported.
    b = np.clip(a.astype(np.float32) * 0.62 + 12, 0, 255).astype(np.uint8)
    snap_a = make_snapshot(a, specs_a, snapshot_id=1)
    snap_b = make_snapshot(b, specs_a, snapshot_id=2, ts="2026-01-01T00:01:00+00:00")
    result = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None)
    assert result.changes == []
    assert result.unchanged == 3


def test_embedding_gate_blocks_pure_geometry_match(cfg: EchoConfig) -> None:
    a = textured_background(4)
    draw_object(a, (100, 100, 220, 220), (20, 80, 160), "cup")
    snap_a = make_snapshot(a, [("cup", (100, 100, 220, 220), 11)], snapshot_id=1)
    # Identical bbox, but a completely different appearance embedding.
    snap_b = make_snapshot(a, [("cup", (100, 100, 220, 220), 99)], snapshot_id=2)
    result = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None)
    assert {c.change_type for c in result.changes} == {ADDED, REMOVED}


def test_iou_gate_blocks_large_displacement(cfg: EchoConfig) -> None:
    a = textured_background(5)
    draw_object(a, (50, 200, 130, 280), (10, 120, 60), "bottle")
    b = a.copy()
    draw_object(b, (400, 200, 480, 280), (10, 120, 60), "bottle")
    snap_a = make_snapshot(a, [("bottle", (50, 200, 130, 280), 7)], snapshot_id=1)
    snap_b = make_snapshot(b, [("bottle", (400, 200, 480, 280), 7)], snapshot_id=2)
    result = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None)
    # IoU is 0, so the strict two-gate contract reports a removal + addition.
    assert {c.change_type for c in result.changes} == {ADDED, REMOVED}


def test_move_threshold_is_configurable(cfg: EchoConfig) -> None:
    a = textured_background(6)
    draw_object(a, (200, 200, 300, 300), (90, 30, 30), "vase")
    b = a.copy()
    draw_object(b, (220, 200, 320, 300), (90, 30, 30), "vase")  # 20 px
    snap_a = make_snapshot(a, [("vase", (200, 200, 300, 300), 21)], snapshot_id=1)
    snap_b = make_snapshot(b, [("vase", (220, 200, 320, 300), 21)], snapshot_id=2)

    cfg.diff.move_threshold_px = 25
    assert diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None).changes == []
    cfg.diff.move_threshold_px = 15
    moved = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None).changes
    assert len(moved) == 1 and moved[0].change_type == MOVED


def test_persistence_and_db_roundtrip(cfg: EchoConfig) -> None:
    a, b, specs_a, specs_b = _three_object_scene()
    conn = history.connect(cfg.db_path)
    history.init_db(cfg.db_path)
    try:
        snap_a = persist_snapshot(a, make_snapshot(a, specs_a).objects, cfg=cfg, conn=conn)
        snap_b = persist_snapshot(
            b,
            make_snapshot(b, specs_b).objects,
            cfg=cfg,
            conn=conn,
            ts="2026-01-01T00:01:00+00:00",
        )
        assert snap_a.id is not None and snap_b.id is not None
        stored = history.get_snapshot_with_objects(conn, snap_a.id)
        assert stored is not None
        assert len(stored["objects"]) == 3
        assert stored["objects"][0]["embedding"] is not None
        assert stored["objects"][0]["embedding"].shape == (384,)

        result = diff_from_db(conn, snap_a.id, snap_b.id, cfg)
        assert result.from_snapshot == snap_a.id
        rows = history.get_changes(conn, snap_a.id, snap_b.id)
        assert len(rows) == 3
        assert {r["change_type"] for r in rows} == {ADDED, REMOVED, MOVED}
        for row in rows:
            assert row["evidence_frame"]
            assert Path(row["evidence_frame"]).exists()

        cached = diff_from_db(conn, snap_a.id, snap_b.id, cfg)
        assert cached.cached is True
        assert len(cached.changes) == 3
    finally:
        conn.close()
