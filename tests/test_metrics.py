"""Labeled-set evaluation harness for ECHOFRAME.

The benchmark pins perception artifacts (YOLO11 boxes + DINOv2 embeddings) in
each pair directory, so this test measures the versioning/diff engine
deterministically.  Regenerate the artifacts with real models via
``scripts/generate_labeled_pairs.py``.

Run:
    pytest tests/test_metrics.py -q
    make eval
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import get_config  # noqa: E402
from versioning.scene_diff import ChangeEvent, diff_snapshots  # noqa: E402
from versioning.snapshots import snapshot_from_records  # noqa: E402

DATASET_DIR = ROOT / "data" / "labeled_pairs"
DOCS_DIR = ROOT / "docs"
MIN_PRECISION = 0.75
MIN_RECALL = 0.70
MAX_FPR = 0.20
IOU_MATCH = 0.30
CLASSES = ("added", "removed", "moved")


@dataclass
class ClassCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: "ClassCounts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class PairResult:
    pair: str
    per_class: dict[str, ClassCounts]
    predicted: int
    ground_truth: int
    negatives: int
    lighting: dict[str, str] = field(default_factory=dict)

    @property
    def fp(self) -> int:
        return sum(c.fp for c in self.per_class.values())

    @property
    def fn(self) -> int:
        return sum(c.fn for c in self.per_class.values())

    @property
    def tp(self) -> int:
        return sum(c.tp for c in self.per_class.values())


def _iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _pred_box(change: ChangeEvent, change_type: str) -> list[float]:
    if change_type == "moved":
        return list(change.delta.get("to_bbox") or change.bbox)
    return list(change.bbox)


def _gt_box(gt: dict[str, Any], change_type: str) -> list[float]:
    if change_type == "moved":
        return list(gt.get("to_bbox") or gt.get("bbox") or [])
    return list(gt.get("bbox") or [])


def match_changes(
    gt_items: list[dict[str, Any]], preds: list[ChangeEvent], change_type: str
) -> ClassCounts:
    counts = ClassCounts()
    used: set[int] = set()
    for gt in gt_items:
        gt_label = str(gt.get("label", "")).lower()
        gt_box = _gt_box(gt, change_type)
        best_idx, best_iou = None, IOU_MATCH
        for idx, pred in enumerate(preds):
            if idx in used or pred.object_label.lower() != gt_label:
                continue
            score = _iou(_pred_box(pred, change_type), gt_box)
            if change_type == "moved" and gt.get("from_bbox"):
                score = max(score, _iou(pred.delta.get("from_bbox", pred.bbox), gt["from_bbox"]))
            if score >= best_iou:
                best_idx, best_iou = idx, score
        if best_idx is None:
            counts.fn += 1
        else:
            counts.tp += 1
            used.add(best_idx)
    counts.fp = len(preds) - len(used)
    return counts


def load_pair(pair_dir: Path, cfg) -> tuple[list[ChangeEvent], dict[str, Any], dict[str, str]]:
    gt = json.loads((pair_dir / "ground_truth.json").read_text(encoding="utf-8"))
    det = json.loads((pair_dir / "detections.json").read_text(encoding="utf-8"))
    frame_a = cv2.imread(str(pair_dir / "a.jpg"), cv2.IMREAD_COLOR)
    frame_b = cv2.imread(str(pair_dir / "b.jpg"), cv2.IMREAD_COLOR)
    if frame_a is None or frame_b is None:
        raise AssertionError(f"missing frames in {pair_dir}")
    width, height = int(det.get("width", frame_a.shape[1])), int(det.get("height", frame_a.shape[0]))
    snap_a = snapshot_from_records(
        det["a"],
        snapshot_id=1,
        ts="2026-01-01T00:00:00+00:00",
        frame_path=str(pair_dir / "a.jpg"),
        width=width,
        height=height,
        frame=frame_a,
        lighting_tag_value=det.get("meta", {}).get("lighting_a"),
    )
    snap_b = snapshot_from_records(
        det["b"],
        snapshot_id=2,
        ts="2026-01-01T00:01:00+00:00",
        frame_path=str(pair_dir / "b.jpg"),
        width=width,
        height=height,
        frame=frame_b,
        lighting_tag_value=det.get("meta", {}).get("lighting_b"),
    )
    result = diff_snapshots(snap_a, snap_b, cfg, evidence_dir=None, save_evidence=False)
    lighting = gt.get("lighting") or {
        "a": str(det.get("meta", {}).get("lighting_a")),
        "b": str(det.get("meta", {}).get("lighting_b")),
    }
    return result.changes, gt, lighting


def evaluate(dataset_dir: Path = DATASET_DIR) -> tuple[list[PairResult], dict[str, ClassCounts], dict[str, Any]]:
    if not dataset_dir.exists():
        raise AssertionError(
            f"labeled dataset missing at {dataset_dir}; run scripts/generate_labeled_pairs.py"
        )
    pair_dirs = sorted(p for p in dataset_dir.glob("pair_*") if (p / "ground_truth.json").exists())
    if len(pair_dirs) < 20:
        raise AssertionError(f"need at least 20 labeled pairs, found {len(pair_dirs)}")
    cfg = get_config()
    totals = {cls: ClassCounts() for cls in CLASSES}
    results: list[PairResult] = []
    total_negatives = 0
    total_gt = 0
    total_pred = 0
    lighting_changes = 0

    for pair_dir in pair_dirs:
        preds, gt, lighting = load_pair(pair_dir, cfg)
        per_class: dict[str, ClassCounts] = {}
        for cls in CLASSES:
            per_class[cls] = match_changes(gt.get(cls, []), [p for p in preds if p.change_type == cls], cls)
            totals[cls].add(per_class[cls])
        negatives = len(gt.get("unchanged", []))
        total_negatives += negatives
        total_gt += sum(len(gt.get(cls, [])) for cls in CLASSES)
        total_pred += len(preds)
        if lighting.get("a") != lighting.get("b"):
            lighting_changes += 1
        results.append(
            PairResult(
                pair=pair_dir.name,
                per_class=per_class,
                predicted=len(preds),
                ground_truth=sum(len(gt.get(cls, [])) for cls in CLASSES),
                negatives=negatives,
                lighting=lighting,
            )
        )

    overall = ClassCounts()
    for cls in CLASSES:
        overall.add(totals[cls])
    fp = overall.fp
    fpr = fp / (fp + total_negatives) if (fp + total_negatives) else 0.0
    meta = {
        "pairs": len(pair_dirs),
        "ground_truth_changes": total_gt,
        "predicted_changes": total_pred,
        "negatives": total_negatives,
        "lighting_changes": lighting_changes,
        "fp": fp,
        "fpr": fpr,
        "precision": overall.precision,
        "recall": overall.recall,
        "f1": overall.f1,
        "manifest": _read_manifest(dataset_dir),
    }
    return results, totals, meta


def _read_manifest(dataset_dir: Path) -> dict[str, Any]:
    path = dataset_dir / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_metrics_md(
    results: list[PairResult],
    per_class: dict[str, ClassCounts],
    meta: dict[str, Any],
    output: Path = DOCS_DIR / "metrics.md",
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    overall = ClassCounts()
    for counts in per_class.values():
        overall.add(counts)
    fpr = meta["fpr"]
    manifest = meta.get("manifest") or {}
    detector = manifest.get("detector", "yolo11n")
    embedder = manifest.get("embedder", "dinov2_vits14")

    lines = [
        "# ECHOFRAME metrics",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ",
        f"Dataset: `{DATASET_DIR.relative_to(ROOT).as_posix()}` ({meta['pairs']} labeled pairs, "
        f"{meta['ground_truth_changes']} ground-truth changes, {meta['negatives']} unchanged-object negatives, "
        f"{meta['lighting_changes']} pairs with a lighting-tag change)  ",
        f"Perception artifacts: **{detector}** boxes + **{embedder}** embeddings, pinned per pair  ",
        "Command: `make eval` (equivalently `pytest tests/test_metrics.py -q`)",
        "",
        "## Acceptance gates",
        "",
        "| Gate | Threshold | Result | Status |",
        "|---|---|---|---|",
        f"| Precision | >= {MIN_PRECISION:.2f} | {overall.precision:.3f} | "
        f"{'PASS' if overall.precision >= MIN_PRECISION else 'FAIL'} |",
        f"| Recall | >= {MIN_RECALL:.2f} | {overall.recall:.3f} | "
        f"{'PASS' if overall.recall >= MIN_RECALL else 'FAIL'} |",
        f"| False-positive rate | <= {MAX_FPR:.2f} | {fpr:.3f} | "
        f"{'PASS' if fpr <= MAX_FPR else 'FAIL'} |",
        "",
        "## Overall (all change classes)",
        "",
        "| TP | FP | FN | TN (unchanged objects) | Precision | Recall | F1 | FPR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {overall.tp} | {overall.fp} | {overall.fn} | {meta['negatives']} | "
        f"{overall.precision:.3f} | {overall.recall:.3f} | {overall.f1:.3f} | {fpr:.3f} |",
        "",
        "## Per class",
        "",
        "| Class | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        c = per_class[cls]
        lines.append(
            f"| {cls} | {c.tp} | {c.fp} | {c.fn} | {c.precision:.3f} | {c.recall:.3f} | {c.f1:.3f} |"
        )
    lines += [
        "",
        "## Per pair",
        "",
        "| Pair | Lighting A -> B | GT changes | Predicted | TP | FP | FN | Unchanged |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.pair} | {r.lighting.get('a', '?')} -> {r.lighting.get('b', '?')} | "
            f"{r.ground_truth} | {r.predicted} | {r.tp} | {r.fp} | {r.fn} | {r.negatives} |"
        )
    lines += [
        "",
        "## Definitions",
        "",
        "- A prediction is a true positive when its class and label match a ground-truth change and the "
        f"relevant bbox IoU is at least {IOU_MATCH:.2f}. Moved events may match on the destination or source bbox.",
        "- **FPR** is event-level: `FP / (FP + TN)`, where TN is the number of objects that are present "
        "unchanged in both snapshots (the negative comparisons). It answers: *when nothing changed, how often "
        "does ECHOFRAME raise a false alarm?*",
        "- Lighting tags are derived from LAB luma and color cast. Every pair is rendered with independent "
        "exposure/white-balance/JPEG noise; two pairs (10 and 21) intentionally differ in lighting only.",
        "- The benchmark pins real YOLO11n detections and real DINOv2 ViT-S/14 embeddings into "
        "`detections.json`. It does not do pixel differencing. Regenerate artifacts with "
        "`python scripts/generate_labeled_pairs.py --pairs 22 --seed 7 --force`.",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def run_eval(write: bool = True) -> tuple[list[PairResult], dict[str, ClassCounts], dict[str, Any]]:
    results, per_class, meta = evaluate()
    if write:
        write_metrics_md(results, per_class, meta)
    return results, per_class, meta


def test_labeled_set_quality() -> None:
    results, per_class, meta = run_eval(write=True)
    overall = ClassCounts()
    for counts in per_class.values():
        overall.add(counts)
    assert len(results) >= 20, f"only {len(results)} pairs"
    assert overall.precision >= MIN_PRECISION, (
        f"precision {overall.precision:.3f} < {MIN_PRECISION}; see docs/metrics.md"
    )
    assert overall.recall >= MIN_RECALL, f"recall {overall.recall:.3f} < {MIN_RECALL}"
    assert meta["fpr"] <= MAX_FPR, f"FPR {meta['fpr']:.3f} > {MAX_FPR}"
    # Every class must be represented in the labeled set.
    for cls in CLASSES:
        assert per_class[cls].tp > 0, f"no true positives for {cls}"


if __name__ == "__main__":
    results, per_class, meta = run_eval(write=True)
    print(f"pairs={len(results)} precision={meta['precision']:.3f} recall={meta['recall']:.3f} "
          f"f1={meta['f1']:.3f} fpr={meta['fpr']:.3f}")
    print(f"wrote {DOCS_DIR / 'metrics.md'}")
    ok = (
        meta["precision"] >= MIN_PRECISION
        and meta["recall"] >= MIN_RECALL
        and meta["fpr"] <= MAX_FPR
    )
    raise SystemExit(0 if ok else 1)
