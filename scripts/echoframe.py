"""ECHOFRAME command line.

    python scripts/echoframe.py snapshot --frame data/labeled_pairs/pair_00/a.jpg
    python scripts/echoframe.py snapshot                 # webcam
    python scripts/echoframe.py timeline
    python scripts/echoframe.py diff --from 1 --to 2
    python scripts/echoframe.py query "did the laptop move"
"""

from __future__ import annotations

import argparse
import json
import logging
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
from versioning.snapshots import SnapshotBuilder, capture_frame, persist_snapshot  # noqa: E402


def _snapshot(args, cfg) -> int:
    conn = history.connect(cfg.db_path)
    try:
        history.init_db(cfg.db_path)
        if args.frame:
            frame = cv2.imread(args.frame, cv2.IMREAD_COLOR)
            if frame is None:
                raise SystemExit(f"could not read {args.frame}")
        else:
            frame = capture_frame(cfg, args.camera)
        builder = SnapshotBuilder(cfg)
        detections = builder.perceive(frame)
        snap = persist_snapshot(frame, detections, cfg=cfg, conn=conn)
        print(json.dumps(snap.to_dict(include_embeddings=False), indent=2))
        return 0
    finally:
        conn.close()


def _timeline(cfg) -> int:
    conn = history.connect(cfg.db_path)
    try:
        history.init_db(cfg.db_path)
        print(json.dumps({"snapshots": history.list_snapshots(conn)}, indent=2))
    finally:
        conn.close()
    return 0


def _diff(args, cfg) -> int:
    conn = history.connect(cfg.db_path)
    try:
        history.init_db(cfg.db_path)
        if args.from_ is None or args.to is None:
            snaps = history.list_snapshots(conn)
            if len(snaps) < 2:
                raise SystemExit("need at least two snapshots; run `snapshot` first")
            args.from_, args.to = snaps[-2]["id"], snaps[-1]["id"]
        result = diff_from_db(conn, args.from_, args.to, cfg, recompute=args.recompute)
        print(json.dumps(result.to_dict(), indent=2))
    finally:
        conn.close()
    return 0


def _query(args, cfg) -> int:
    conn = history.connect(cfg.db_path)
    try:
        history.init_db(cfg.db_path)
        result = answer_question(conn, args.question)
        print(result.answer)
        print(json.dumps(result.to_dict(), indent=2))
    finally:
        conn.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="echoframe")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="capture + perceive + persist")
    p_snap.add_argument("--frame", default=None)
    p_snap.add_argument("--camera", type=int, default=None)

    sub.add_parser("timeline", help="list snapshots")

    p_diff = sub.add_parser("diff", help="diff two snapshots")
    p_diff.add_argument("--from", dest="from_", type=int, default=None)
    p_diff.add_argument("--to", type=int, default=None)
    p_diff.add_argument("--recompute", action="store_true")

    p_query = sub.add_parser("query", help="rule-based natural language query")
    p_query.add_argument("question")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = get_config(reload=True, path=args.config)
    cfg.ensure_dirs()
    if args.command == "snapshot":
        return _snapshot(args, cfg)
    if args.command == "timeline":
        return _timeline(cfg)
    if args.command == "diff":
        return _diff(args, cfg)
    if args.command == "query":
        return _query(args, cfg)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
