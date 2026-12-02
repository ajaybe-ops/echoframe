"""ECHOFRAME FastAPI service.

Endpoints
---------
POST /snapshot            capture (webcam or upload) + YOLO11/ByteTrack/SAM2/DINOv2
GET  /timeline            snapshots ordered by timestamp
GET  /diff?from=&to=      persisted changes, or compute+persist on first call
GET  /evidence/{id}       annotated JPEG evidence for a change
POST /query               rule-based NL question over the changes table
GET  /snapshot/{id}       snapshot metadata + objects
GET  /snapshot/{id}/frame original frame
GET  /health              liveness + counts
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api.nl_query import answer_question
from config import EchoConfig, get_config
from versioning import history
from versioning.scene_diff import diff_from_db
from versioning.snapshots import SnapshotBuilder, capture_frame, load_snapshot, persist_snapshot

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("echoframe.api")

cfg: EchoConfig = get_config()
cfg.ensure_dirs()
history.init_db(cfg.db_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.builder = None
    app.state.lock = threading.Lock()
    get_config()
    cfg.ensure_dirs()
    history.init_db(cfg.db_path)
    log.info("ECHOFRAME API ready; db=%s", cfg.db_path)
    yield


app = FastAPI(
    title="ECHOFRAME",
    version="0.1.0",
    description="Visual version control for a physical desk scene.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_conn():
    conn = history.connect(cfg.db_path)
    try:
        yield conn
    finally:
        conn.close()


def get_builder() -> SnapshotBuilder:
    builder = getattr(app.state, "builder", None)
    if builder is not None:
        return builder
    with app.state.lock:
        if getattr(app.state, "builder", None) is None:
            from perception.embedder import build_embedder
            from perception.detector import YOLODetector
            from perception.segmentation import SAM2Segmenter
            from perception.tracker import ByteTrackTracker

            app.state.builder = SnapshotBuilder(
                cfg,
                detector=YOLODetector(cfg.detector),
                tracker=ByteTrackTracker(cfg.tracker),
                segmenter=SAM2Segmenter(cfg.segmentation),
                embedder=build_embedder(cfg.embedder),
            )
        return app.state.builder


# --------------------------------------------------------------------- models
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class SnapshotResponse(BaseModel):
    id: int | None
    ts: str
    frame_path: str
    width: int
    height: int
    lighting_tag: str | None
    object_count: int
    objects: list[dict[str, Any]]


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health(conn=Depends(get_conn)) -> dict[str, Any]:
    return {
        "status": "ok",
        "snapshots": len(history.list_snapshots(conn, limit=10000)),
        "changes": history.count_changes(conn),
        "models": {
            "detector": cfg.detector.model,
            "segmentation": cfg.segmentation.model,
            "embedder": cfg.embedder.model,
            "tracker": "bytetrack",
        },
    }


@app.post("/snapshot", response_model=SnapshotResponse)
async def create_snapshot(
    file: UploadFile | None = File(default=None),
    frame_path: str | None = Query(default=None, description="Read a frame from disk instead of the webcam"),
    camera_index: int | None = Query(default=None),
    conn=Depends(get_conn),
):
    """Capture a frame and run the full perception pipeline.

    Pass multipart ``file`` to upload a frame, ``frame_path`` for an offline
    frame, or nothing to grab the configured webcam.
    """
    if file is not None:
        raw = await file.read()
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "uploaded file is not a readable image")
    elif frame_path:
        frame = cv2.imread(str(Path(frame_path)), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, f"could not read frame_path: {frame_path}")
    else:
        try:
            frame = await run_in_threadpool(capture_frame, cfg, camera_index)
        except Exception as exc:
            raise HTTPException(503, f"camera capture failed: {exc}") from exc

    try:
        builder = get_builder()

        def _work():
            detections = builder.perceive(frame)
            return persist_snapshot(frame, detections, cfg=cfg, conn=conn)

        snap = await run_in_threadpool(_work)
    except Exception as exc:
        log.exception("snapshot pipeline failed")
        raise HTTPException(503, f"perception pipeline unavailable: {exc}") from exc

    return SnapshotResponse(
        id=snap.id,
        ts=snap.ts,
        frame_path=snap.frame_path,
        width=snap.width,
        height=snap.height,
        lighting_tag=snap.lighting_tag,
        object_count=len(snap.objects),
        objects=[o.to_record(include_embedding=False) for o in snap.objects],
    )


@app.get("/timeline")
def timeline(conn=Depends(get_conn)) -> dict[str, Any]:
    snapshots = history.list_snapshots(conn)
    return {"snapshots": snapshots, "count": len(snapshots)}


@app.get("/snapshot/{snapshot_id}")
def get_snapshot(snapshot_id: int, conn=Depends(get_conn)) -> dict[str, Any]:
    snap = load_snapshot(conn, snapshot_id)
    if snap is None:
        raise HTTPException(404, f"snapshot {snapshot_id} not found")
    return snap.to_dict()


@app.get("/snapshot/{snapshot_id}/frame")
def get_snapshot_frame(snapshot_id: int, conn=Depends(get_conn)) -> FileResponse:
    snap = history.get_snapshot(conn, snapshot_id)
    if snap is None:
        raise HTTPException(404, f"snapshot {snapshot_id} not found")
    path = Path(snap["frame_path"])
    if not path.exists():
        raise HTTPException(404, f"frame file missing for snapshot {snapshot_id}")
    return FileResponse(str(path), media_type="image/jpeg")


@app.get("/diff")
def diff(
    from_: int = Query(..., alias="from"),
    to: int = Query(...),
    recompute: bool = Query(False, description="Ignore cached rows and rerun the diff engine"),
    conn=Depends(get_conn),
) -> dict[str, Any]:
    if from_ == to:
        raise HTTPException(400, "from and to must be different snapshots")
    if history.get_snapshot(conn, from_) is None or history.get_snapshot(conn, to) is None:
        raise HTTPException(404, "snapshot not found")
    try:
        result = diff_from_db(
            conn,
            from_,
            to,
            cfg,
            persist=True,
            recompute=recompute,
            save_evidence=True,
        )
    except Exception as exc:
        log.exception("diff failed")
        raise HTTPException(500, f"diff failed: {exc}") from exc
    return result.to_dict()


@app.get("/evidence/{change_id}")
def evidence(change_id: int, conn=Depends(get_conn)) -> FileResponse:
    change = history.get_change(conn, change_id)
    if change is None:
        raise HTTPException(404, f"change {change_id} not found")
    path = change.get("evidence_frame")
    if not path or not Path(path).exists():
        raise HTTPException(404, f"no evidence file recorded for change {change_id}")
    return FileResponse(str(path), media_type="image/jpeg")


@app.get("/changes")
def changes(
    since: str | None = Query(default=None),
    limit: int = Query(100, ge=1, le=1000),
    conn=Depends(get_conn),
) -> dict[str, Any]:
    rows = history.query_changes(conn, since=since, limit=limit)
    return {"changes": rows, "count": len(rows)}


@app.post("/query")
def query(body: QueryRequest, conn=Depends(get_conn)) -> dict[str, Any]:
    result = answer_question(
        conn,
        body.question,
        default_window_minutes=cfg.query.default_window_minutes,
    )
    return result.to_dict()
