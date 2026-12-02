# ECHOFRAME metrics

Generated: 2026-12-02T07:19:44+00:00  
Dataset: `data/labeled_pairs` (22 labeled pairs, 42 ground-truth changes, 57 unchanged-object negatives, 12 pairs with a lighting-tag change)  
Perception artifacts: **onnx** boxes + **dinov2_vits14_onnx** embeddings, pinned per pair  
Command: `make eval` (equivalently `pytest tests/test_metrics.py -q`)

## Acceptance gates

| Gate | Threshold | Result | Status |
|---|---|---|---|
| Precision | >= 0.75 | 0.953 | PASS |
| Recall | >= 0.70 | 0.976 | PASS |
| False-positive rate | <= 0.20 | 0.034 | PASS |

## Overall (all change classes)

| TP | FP | FN | TN (unchanged objects) | Precision | Recall | F1 | FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 41 | 2 | 1 | 57 | 0.953 | 0.976 | 0.965 | 0.034 |

## Per class

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| added | 11 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| removed | 17 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| moved | 13 | 2 | 1 | 0.867 | 0.929 | 0.897 |

## Per pair

| Pair | Lighting A -> B | GT changes | Predicted | TP | FP | FN | Unchanged |
|---|---|---:|---:|---:|---:|---:|---:|
| pair_00 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_01 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_02 | normal/cool -> dark/cool | 3 | 3 | 3 | 0 | 0 | 2 |
| pair_03 | normal/cool -> dark/cool | 3 | 3 | 3 | 0 | 0 | 2 |
| pair_04 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_05 | normal/cool -> normal/cool | 3 | 4 | 2 | 2 | 1 | 2 |
| pair_06 | normal/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_07 | normal/cool -> dark/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_08 | dark/cool -> dark/cool | 1 | 1 | 1 | 0 | 0 | 3 |
| pair_09 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_10 | normal/cool -> normal/cool | 0 | 0 | 0 | 0 | 0 | 4 |
| pair_11 | dark/cool -> dark/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_12 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_13 | dark/cool -> dark/cool | 3 | 3 | 3 | 0 | 0 | 2 |
| pair_14 | normal/cool -> dark/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_15 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_16 | dark/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_17 | dark/cool -> dark/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_18 | normal/cool -> normal/cool | 1 | 1 | 1 | 0 | 0 | 3 |
| pair_19 | dark/cool -> dark/cool | 2 | 2 | 2 | 0 | 0 | 3 |
| pair_20 | normal/cool -> normal/cool | 2 | 2 | 2 | 0 | 0 | 2 |
| pair_21 | dark/cool -> normal/cool | 0 | 0 | 0 | 0 | 0 | 4 |

## Definitions

- A prediction is a true positive when its class and label match a ground-truth change and the relevant bbox IoU is at least 0.30. Moved events may match on the destination or source bbox.
- **FPR** is event-level: `FP / (FP + TN)`, where TN is the number of objects that are present unchanged in both snapshots (the negative comparisons). It answers: *when nothing changed, how often does ECHOFRAME raise a false alarm?*
- Lighting tags are derived from LAB luma and color cast. Every pair is rendered with independent exposure/white-balance/JPEG noise; two pairs (10 and 21) intentionally differ in lighting only.
- The benchmark pins real YOLO11n detections and real DINOv2 ViT-S/14 embeddings into `detections.json`. It does not do pixel differencing. Regenerate artifacts with `python scripts/generate_labeled_pairs.py --pairs 22 --seed 7 --force`.
