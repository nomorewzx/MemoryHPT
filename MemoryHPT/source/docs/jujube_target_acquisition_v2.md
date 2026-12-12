# Jujube target acquisition v2

## Changes

1. Detector hard negatives: confirmed gripper and leaf false-positive tracks are
   cropped from rollout wrist video and added as empty-label YOLO images. Full
   frames are not used as empty negatives because they can contain real fruit.
2. Candidate selection: the fixed gripper-point geometry prior is reduced from
   0.85 to 0.25; detector confidence increases from 0.15 to 0.75.
3. Pre-commit verification: detections are associated into short multi-candidate
   tracklets. A tracklet needs three hits and must pass an independent SAM2 box
   consistency check before `target_instance_id` is allocated and
   `target_valid=true` is published.

The existing post-commit SAM2 plus optical-flow path is unchanged.

## Hard-negative detector

- Dataset: `/home/zxwang/repos/pick-target-annotator/workspace/jujube_rollout_hard_negatives_v1`
- Confirmed negatives: 48 crops (11 gripper/robot, 37 leaf)
- Recommended checkpoint:
  `/home/zxwang/repos/pick-target-annotator/runs/jujube_detector_hardneg_head_v3/yolov8s_jujube_hardneg_head/weights/best.pt`
- Training: 5 epochs, AdamW `lr0=1e-4`, backbone frozen, detection head only.

The unrestricted v2 fine-tune is rejected because it reduced test recall and
mAP50 too much. It must not be used for rollout.

### Offline detector results

| Metric | Original | Head-only v3 |
|---|---:|---:|
| Test precision | 0.834 | 0.848 |
| Test recall | 0.777 | 0.763 |
| Test mAP50 | 0.800 | 0.792 |
| Test mAP50-95 | 0.362 | 0.361 |
| Confirmed false-track frames at confidence >= 0.35 | 12/48 | 2/48 |

The hard-negative frames are training evidence, not a held-out test set. Their
large improvement is useful for regression checking but should not be treated as
an unbiased detector benchmark.

## Acquisition defaults

```text
selection geometry weight:       0.25
selection confidence weight:     0.75
tracklet hits:                    3
tracklet association IoU:        0.25
tracklet maximum misses:          1
pre-commit YOLO/SAM2 IoU:         0.30
pre-commit center distance:       0.12 normalized image diagonal
pre-commit SAM2 timeout:          0.50 s
```

During the 800-frame replay containing the previously observed gripper and leaf
failures, the gripper false-positive segment at frames 272-302 produced no
commitment. The old leaf commitment was also avoided; acquisition waited until
a real green jujube became visible at frame 417 and then committed it.

