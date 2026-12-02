# Labeled pairs

22 scene pairs with known added / removed / moved changes.

Each directory contains:

```
pair_XX/
├── a.jpg               before frame
├── b.jpg               after frame (different lighting + small camera transform)
├── ground_truth.json   expected changes and unchanged objects
└── detections.json     pinned YOLO11n boxes + DINOv2 ViT-S/14 embeddings
```

## ground_truth.json

```json
{
  "pair": "pair_00",
  "added":   [{"label": "bowl", "bbox": [x1, y1, x2, y2], "scene_xy": [0.5, 0.5]}],
  "removed": [{"label": "vase", "bbox": [x1, y1, x2, y2], "scene_xy": [0.5, 0.5]}],
  "moved":   [{"label": "bottle", "from_bbox": [...], "to_bbox": [...],
               "distance_px": 40.4, "direction": "up-right"}],
  "unchanged": ["cup", "banana"],
  "lighting": {"a": "normal/cool", "b": "dark/cool"}
}
```

`unchanged` is the negative set used for the false-positive rate. Pair indices `10` and `21` are negative pairs: zero changes, lighting-only differences.

## detections.json

```json
{
  "a": [{"label": "bottle", "bbox": [...], "confidence": 0.84, "embedding": [0.01, ...]}],
  "b": [...],
  "width": 960,
  "height": 640,
  "meta": {"detector": "onnx", "embedder": "dinov2_vits14_onnx", "lighting_a": "...", "lighting_b": "..."}
}
```

The benchmark isolates the **versioning** problem: detections and embeddings are pinned so precision/recall are deterministic and do not depend on model downloads in CI. The artifacts are produced by real pretrained models; no training is involved.

## How the pairs were made

1. Extract object crops from the COCO128 sample with GrabCut.
2. Validate each crop with YOLO11n (must be detected in 2 of 3 bare-desk renders).
3. Place 4 unique objects on a procedural wooden desk with fixed ORB calibration stickers.
4. Apply 1–2 known changes (or zero for negative pairs).
5. Relight A/B independently (gamma, white balance, JPEG noise) and apply a small independent camera warp.
6. Run YOLO11n on both frames, pin one detection per intended object, compute DINOv2 embeddings.
7. Reject and retry any pair where a detector misses an intended object or a move lands below the 31 px ground-truth threshold.

## Regenerate

```bash
# one-time COCO128 download
python - <<'PY'
import requests
url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
open("data/raw/coco128.zip", "wb").write(requests.get(url, timeout=120).content)
PY
# unzip to data/raw/coco128 (must contain coco128/{images,labels}/train2017)

python scripts/generate_labeled_pairs.py --pairs 22 --seed 7 --force
```

The generator is deterministic for a fixed seed and model export, but YOLO inference can vary slightly across onnxruntime versions. The committed artifacts are the pinned evaluation set.
