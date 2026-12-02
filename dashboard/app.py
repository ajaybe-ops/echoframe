"""ECHOFRAME Streamlit dashboard.

Three panels: timeline, side-by-side diff, evidence gallery.  Everything is
loaded through the FastAPI service (never SQLite directly).

Run:
    uvicorn api.main:app --reload
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Any

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

API = os.environ.get("ECHOFRAME_API_URL", "http://127.0.0.1:8000").rstrip("/")
COLORS = {
    "added": (46, 204, 113),
    "removed": (231, 76, 60),
    "moved": (241, 196, 15),
}
FADED = (120, 120, 120)


st.set_page_config(page_title="ECHOFRAME", page_icon="▣", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem;}
      h1 {letter-spacing: -0.03em;}
      .ef-muted {color: #7a7a7a; font-size: 0.9rem;}
      .ef-answer {border-left: 4px solid #2ecc71; padding: 0.6rem 1rem; background: #f6f8f7;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ API helpers
def _get(path: str, **params) -> dict[str, Any] | None:
    try:
        response = requests.get(f"{API}{path}", params=params, timeout=20)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.session_state["api_error"] = str(exc)
        return None


def _post(path: str, payload: dict[str, Any] | None = None, timeout: int = 120) -> dict[str, Any] | None:
    try:
        response = requests.post(f"{API}{path}", json=payload or {}, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.session_state["api_error"] = str(exc)
        return None


@st.cache_data(ttl=3, show_spinner=False)
def fetch_timeline() -> dict[str, Any]:
    return _get("/timeline") or {"snapshots": []}


@st.cache_data(ttl=3, show_spinner=False)
def fetch_snapshot(snapshot_id: int) -> dict[str, Any] | None:
    return _get(f"/snapshot/{snapshot_id}")


@st.cache_data(ttl=3, show_spinner=False)
def fetch_diff(from_id: int, to_id: int, recompute: bool = False) -> dict[str, Any] | None:
    return _get("/diff", **{"from": from_id, "to": to_id, "recompute": str(recompute).lower()})


@st.cache_data(ttl=10, show_spinner=False)
def fetch_image_bytes(url: str) -> bytes | None:
    try:
        response = requests.get(f"{API}{url}", timeout=20)
        response.raise_for_status()
        return response.content
    except Exception:
        return None


def load_image(snapshot_id: int) -> Image.Image | None:
    data = fetch_image_bytes(f"/snapshot/{snapshot_id}/frame")
    return Image.open(io.BytesIO(data)).convert("RGB") if data else None


def load_evidence(change_id: int) -> Image.Image | None:
    data = fetch_image_bytes(f"/evidence/{change_id}")
    return Image.open(io.BytesIO(data)).convert("RGB") if data else None


# -------------------------------------------------------------------- drawing
def _font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def annotate(
    image: Image.Image,
    objects: list[dict[str, Any]],
    changes: list[dict[str, Any]],
    side: str,
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    sx, sy = width / 960.0, height / 640.0
    font = _font(max(12, int(15 * min(sx, sy))))

    for obj in objects:
        bbox = obj.get("bbox") or []
        if len(bbox) != 4:
            continue
        box = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
        draw.rectangle(box, outline=(200, 200, 200), width=1)
        draw.text((box[0] + 3, box[1] + 2), obj.get("label", "?"), fill=(235, 235, 235), font=font)

    for change in changes:
        ctype = change.get("change_type")
        if side == "a" and ctype not in {"removed", "moved"}:
            continue
        if side == "b" and ctype not in {"added", "moved"}:
            continue
        color = COLORS.get(ctype, (255, 255, 255))
        delta = change.get("delta") or {}
        if ctype == "moved":
            old = delta.get("from_bbox")
            if old:
                box = [old[0] * sx, old[1] * sy, old[2] * sx, old[3] * sy]
                draw.rectangle(box, outline=(150, 150, 150), width=2)
                draw.text((box[0] + 4, box[1] + 18), "was", fill=(210, 210, 210), font=font)
            if side == "a":
                continue
            box_src = delta.get("to_bbox") or change.get("bbox")
        else:
            box_src = change.get("bbox")
        if not box_src:
            continue
        box = [box_src[0] * sx, box_src[1] * sy, box_src[2] * sx, box_src[3] * sy]
        draw.rectangle(box, outline=color, width=4)
        label = f"{ctype.upper()} {change.get('object_label', '')}"
        if ctype == "moved" and delta.get("distance_px") is not None:
            label += f" {float(delta['distance_px']):.0f}px"
        text_bbox = draw.textbbox((box[0], box[1]), label, font=font)
        draw.rectangle(
            [text_bbox[0] - 2, text_bbox[1] - 2, text_bbox[2] + 4, text_bbox[3] + 3],
            fill=color,
        )
        draw.text((box[0] + 2, box[1] - 1), label, fill=(20, 20, 20), font=font)
    return canvas


# ----------------------------------------------------------------------- app
st.title("ECHOFRAME")
st.markdown(
    '<div class="ef-muted">Visual version control for a physical desk. '
    "Snapshots in, state changes out.</div>",
    unsafe_allow_html=True,
)

if "api_error" in st.session_state:
    st.warning(
        f"API unavailable at {API}: {st.session_state['api_error']}. "
        "Start it with `uvicorn api.main:app --reload`."
    )

timeline = fetch_timeline()
snapshots = timeline.get("snapshots", [])

with st.sidebar:
    st.header("Timeline")
    if not snapshots:
        st.info("No snapshots yet. Capture one from the dashboard or POST /snapshot.")
    else:
        st.caption(f"{len(snapshots)} visual commits")
        for snap in reversed(snapshots[-8:]):
            st.markdown(
                f"**#{snap['id']}** · {snap['ts'][:19].replace('T', ' ')}  \n"
                f"<span class='ef-muted'>{snap.get('object_count', 0)} objects · "
                f"{snap.get('lighting_tag') or 'unlabelled'}</span>",
                unsafe_allow_html=True,
            )
    st.divider()
    if st.button("Capture snapshot now", use_container_width=True):
        with st.spinner("Running YOLO11 → ByteTrack → SAM 2 → DINOv2 ..."):
            result = _post("/snapshot", timeout=300)
        if result:
            st.success(f"Captured snapshot #{result['id']} ({result['object_count']} objects)")
            fetch_timeline.clear()
            st.rerun()
    st.divider()
    st.caption("Query the history")
    question = st.text_input(
        "Ask",
        value="what changed on my desk in the last 30 minutes",
        label_visibility="collapsed",
    )
    if st.button("Ask ECHOFRAME", use_container_width=True):
        answer = _post("/query", {"question": question}, timeout=30)
        if answer:
            st.markdown(f"<div class='ef-answer'>{answer['answer']}</div>", unsafe_allow_html=True)
            if answer.get("changes"):
                st.dataframe(
                    [
                        {
                            "type": c["change_type"],
                            "object": c["object_label"],
                            "confidence": c.get("confidence"),
                        }
                        for c in answer["changes"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

if not snapshots:
    st.info(
        "Start the API, then click **Capture snapshot now**. "
        "For a headless demo: `python scripts/demo.py`."
    )
    st.stop()

labels = [
    f"#{s['id']} · {s['ts'][:19].replace('T', ' ')} · {s.get('lighting_tag') or '?'}"
    for s in snapshots
]
id_by_label = {label: s["id"] for label, s in zip(labels, snapshots)}
default_to = len(snapshots) - 1
default_from = max(0, default_to - 1)
col_from, col_to, col_action = st.columns([3, 3, 1])
with col_from:
    from_label = st.selectbox("From snapshot", labels, index=default_from)
with col_to:
    to_label = st.selectbox("To snapshot", labels, index=default_to)
with col_action:
    st.write("")
    st.write("")
    recompute = st.button("Recompute", use_container_width=True)

from_id, to_id = id_by_label[from_label], id_by_label[to_label]
if from_id == to_id:
    st.warning("Choose two different snapshots.")
    st.stop()

diff = fetch_diff(from_id, to_id, recompute)
if diff is None:
    st.error("Could not load the diff. Is the API running?")
    st.stop()

counts = diff.get("counts", {})
m1, m2, m3, m4 = st.columns(4)
m1.metric("Added", counts.get("added", 0))
m2.metric("Removed", counts.get("removed", 0))
m3.metric("Moved", counts.get("moved", 0))
m4.metric("Matched / unchanged", diff.get("unchanged", 0))

align = diff.get("alignment") or {}
st.caption(
    f"alignment: {align.get('method', 'cached')} · inliers {align.get('inliers', '—')} · "
    f"reproj {align.get('reprojection_error', '—')} px · "
    f"{'cached rows' if diff.get('cached') else 'fresh diff'}"
)

snap_a = fetch_snapshot(from_id) or {}
snap_b = fetch_snapshot(to_id) or {}
image_a = load_image(from_id)
image_b = load_image(to_id)
if image_a is None or image_b is None:
    st.error("Snapshot frames are missing on disk.")
    st.stop()

changes = diff.get("changes", [])
left, right = st.columns(2)
with left:
    st.subheader(f"Snapshot A · #{from_id}")
    st.image(annotate(image_a, snap_a.get("objects", []), changes, "a"), use_container_width=True)
with right:
    st.subheader(f"Snapshot B · #{to_id}")
    st.image(annotate(image_b, snap_b.get("objects", []), changes, "b"), use_container_width=True)

st.markdown("### Changes")
if not changes:
    st.success("No state changes: all objects matched under the appearance + geometry gates.")
else:
    for change in changes:
        delta = change.get("delta") or {}
        detail = ""
        if change["change_type"] == "moved":
            detail = (
                f"{delta.get('distance_px', 0):.0f}px {delta.get('direction', '')} · "
                f"IoU {delta.get('iou', 0):.2f} · cos {delta.get('embedding_similarity', 0):.2f}"
            )
        elif change["change_type"] == "added":
            detail = f"confidence {change.get('confidence', 0):.2f}"
        else:
            detail = f"last seen in snapshot #{from_id}"
        st.markdown(
            f"**{change['change_type'].upper()}** · {change['object_label']} · "
            f"<span class='ef-muted'>{detail}</span>",
            unsafe_allow_html=True,
        )

st.markdown("### Evidence gallery")
evidence_changes = [c for c in changes if c.get("id")]
if not evidence_changes:
    st.caption("No persisted evidence for this pair yet. Recompute the diff.")
else:
    columns = st.columns(3)
    for idx, change in enumerate(evidence_changes):
        with columns[idx % 3]:
            image = load_evidence(change["id"])
            if image is not None:
                st.image(image, caption=f"{change['change_type']} · {change['object_label']}", use_container_width=True)
            else:
                st.caption(f"Evidence missing for change #{change['id']}")

with st.expander("Decision trace (alignment + matching gates)"):
    st.code(
        "\n".join(
            [
                f"alignment={align}",
                f"matched={diff.get('matched')} unchanged={diff.get('unchanged')}",
                f"counts={counts}",
            ]
        )
    )
