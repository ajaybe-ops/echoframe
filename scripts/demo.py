"""One-command ECHOFRAME demo using a labeled desk pair.

By default the demo replays the pair's pinned YOLO11 boxes and DINOv2
embeddings, so the result is deterministic and matches the published metrics.
Pass ``--live`` to run the full perception pipeline (YOLO11 -> ByteTrack ->
SAM 2 -> DINOv2) on the same frames instead.  Either way it persists two
snapshots, computes a diff with evidence, and answers a natural language
question.  No webcam required.

    python scripts/demo.py --reset
    python scripts/demo.py --reset --live
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.nl_query import answer_question  # noqa: E402
from config import get_config  # noqa: E402
from versioning import history  # noqa: E402
from versioning.scene_diff import diff_from_db  # noqa: E402
from versioning.snapshots import (  # noqa: E402
    SnapshotBuilder,
    persist_snapshot,
    snapshot_from_records,
)


def _load_pinned(pair_dir: Path, frame_a, frame_b):
    """Replay the real-model artifacts pinned by the benchmark generator."""
    path = pair_dir / "detections.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    width = int(data.get("width") or frame_a.shape[1])
    height = int(data.get("height") or frame_a.shape[0])
    meta = data.get("meta") or {}
    snap_a = snapshot_from_records(
        data["a"],
        snapshot_id=1,
        frame_path=str(pair_dir / "a.jpg"),
        width=width,
        height=height,
        frame=frame_a,
        lighting_tag_value=meta.get("lighting_a"),
    )
    snap_b = snapshot_from_records(
        data["b"],
        snapshot_id=2,
        frame_path=str(pair_dir / "b.jpg"),
        width=width,
        height=height,
        frame=frame_b,
        lighting_tag_value=meta.get("lighting_b"),
    )
    return snap_a.objects, snap_b.objects


def _reset(cfg) -> None:
    for pattern in ("echoframe.db", "echoframe.db-wal", "echoframe.db-shm"):
        path = cfg.data_dir / pattern
        if path.exists():
            path.unlink()
    for directory in (cfg.evidence_dir, cfg.snapshots_dir, cfg.masks_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", default="pair_02")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--dataset", default="data/labeled_pairs")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run YOLO11/ByteTrack/SAM 2/DINOv2 instead of replaying pinned artifacts",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = get_config()
    cfg.ensure_dirs()
    if args.reset:
        _reset(cfg)
    history.init_db(cfg.db_path)

    pair_dir = cfg.path(args.dataset) / args.pair
    if not (pair_dir / "a.jpg").exists():
        candidates = sorted((cfg.path("data/test_pairs")).glob("pair_*"))
        if not candidates:
            raise SystemExit(
                f"No demo pair at {pair_dir}. Run scripts/generate_labeled_pairs.py first."
            )
        pair_dir = candidates[0]

    frame_a = cv2.imread(str(pair_dir / "a.jpg"), cv2.IMREAD_COLOR)
    frame_b = cv2.imread(str(pair_dir / "b.jpg"), cv2.IMREAD_COLOR)
    if frame_a is None or frame_b is None:
        raise SystemExit(f"Could not read demo frames in {pair_dir}")

    print(f"Demo pair: {pair_dir}")
    conn = history.connect(cfg.db_path)
    try:
        pinned = None if args.live else _load_pinned(pair_dir, frame_a, frame_b)
        if pinned is not None:
            print("Replaying pinned YOLO11 boxes + DINOv2 embeddings (use --live for full inference)")
            det_a, det_b = pinned
        else:
            print("Loading YOLO11 / ByteTrack / SAM 2 / DINOv2 ...")
            builder = SnapshotBuilder(cfg)
            print("Perceiving snapshot A ...")
            det_a = builder.perceive(frame_a)
            print("Perceiving snapshot B ...")
            det_b = builder.perceive(frame_b)

        snap_a = persist_snapshot(frame_a, det_a, cfg=cfg, conn=conn, prefix="demo")
        print(f"  snapshot #{snap_a.id}: {len(det_a)} objects")
        snap_b = persist_snapshot(frame_b, det_b, cfg=cfg, conn=conn, prefix="demo")
        print(f"  snapshot #{snap_b.id}: {len(det_b)} objects")

        result = diff_from_db(conn, snap_a.id, snap_b.id, cfg, recompute=True)
        print("\nChanges:")
        for change in result.changes:
            print(f"  {change.change_type:8s} {change.object_label:14s} conf={change.confidence:.2f} "
                  f"evidence={change.evidence_frame}")
        print(f"  added={result.counts['added']} removed={result.counts['removed']} "
              f"moved={result.counts['moved']} unchanged={result.unchanged}")
        print(f"  alignment: {result.alignment.get('method')} "
              f"inliers={result.alignment.get('inliers')}")

        query = answer_question(conn, "what changed on my desk in the last 30 minutes")
        print(f"\nQ: what changed on my desk in the last 30 minutes?\nA: {query.answer}")

        summary = {
            "pair": pair_dir.name,
            "from_snapshot": snap_a.id,
            "to_snapshot": snap_b.id,
            "changes": [c.to_dict() for c in result.changes],
            "counts": result.counts,
            "alignment": result.alignment,
            "answer": query.answer,
        }
        out = cfg.data_dir / "demo_summary.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")
        print("Start the UI: uvicorn api.main:app --reload  &&  streamlit run dashboard/app.py")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
