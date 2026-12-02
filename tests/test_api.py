"""API smoke test: upload -> snapshot -> diff -> evidence -> query."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import config as config_module
from tests.conftest import draw_object, embedding, textured_background


@pytest.fixture
def api(tmp_path: Path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
paths:
  data_dir: data
  snapshots_dir: data/snapshots
  masks_dir: data/masks
  evidence_dir: data/evidence
  db_path: data/api.db
capture:
  warmup_frames: 1
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("ECHOFRAME_CONFIG", str(cfg_path))
    config_module.get_config(reload=True, path=str(cfg_path))
    sys.modules.pop("api.main", None)
    main = importlib.import_module("api.main")

    class FakeBuilder:
        calls = 0

        def perceive(self, frame):
            from perception.detector import Detection

            FakeBuilder.calls += 1
            dets = [
                Detection("cup", (100, 100, 200, 200), 0.9, embedding=embedding(1)),
                Detection("book", (300, 100, 400, 200), 0.9, embedding=embedding(2)),
            ]
            if FakeBuilder.calls > 1:
                dets.append(Detection("cell phone", (480, 300, 540, 370), 0.9, embedding=embedding(3)))
            return dets

    main.get_builder = lambda: FakeBuilder()
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        yield client, main
    config_module.get_config(reload=True, path=str(config_module.DEFAULT_CONFIG))


def test_api_flow(api) -> None:
    client, main = api
    frame = textured_background(2)
    draw_object(frame, (100, 100, 200, 200), (20, 100, 200), "cup")
    draw_object(frame, (300, 100, 400, 200), (200, 100, 20), "book")
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok

    first = client.post("/snapshot", files={"file": ("a.jpg", buf.tobytes(), "image/jpeg")})
    second = client.post("/snapshot", files={"file": ("b.jpg", buf.tobytes(), "image/jpeg")})
    assert first.status_code == 200 and second.status_code == 200
    snap_a, snap_b = first.json()["id"], second.json()["id"]
    assert snap_a != snap_b

    timeline = client.get("/timeline").json()
    assert timeline["count"] == 2

    diff = client.get("/diff", params={"from": snap_a, "to": snap_b}).json()
    assert diff["counts"]["added"] == 1
    assert len(diff["changes"]) == 1
    change = diff["changes"][0]
    assert change["object_label"] == "cell phone"
    assert change["id"] is not None

    evidence = client.get(f"/evidence/{change['id']}")
    assert evidence.status_code == 200
    assert evidence.headers["content-type"].startswith("image/jpeg")
    assert len(evidence.content) > 100

    snapshot = client.get(f"/snapshot/{snap_b}").json()
    assert snapshot["object_count"] == 3
    assert "embedding" not in snapshot["objects"][0]

    answer = client.post("/query", json={"question": "what appeared in the last 30 minutes"}).json()
    assert answer["intent"] == "appeared"
    assert answer["counts"]["added"] == 1

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["snapshots"] == 2
