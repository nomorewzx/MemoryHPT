# Data contract

The training examples use **episode-level EgoVerse Zarr**, not a raw LeRobot recording directory. Place completed `*.zarr` episode directories under the configured dataset root.

The joint/load dual-camera path uses `So100SingleArm.get_keymap(mode="joint_load_dual_camera")` and its paired transform list. The raw episode arrays include:

| Raw field | Use |
| --- | --- |
| `images.front_1`, `images.front_2` | The two image streams, in the format expected by the Zarr reader |
| `obs_joint_pos` | Five arm joints and one gripper state |
| `obs_joint_load` | Joint-load observation |
| `cmd_joint_pos` | Demonstrated joint commands |

Check the actual mappings in [so100.py](../egomimic/rldb/embodiment/so100.py) when exporting data. Episode attributes and embodiment metadata must also match the resolver. Image key names, camera orientation and joint conventions must agree between recording, training and rollout.

The transform creates `observations.images.*`, `observations.state.*` and `actions_joint_query_delta` model fields. Query-relative actions subtract the query-time joint position from the first five dimensions; gripper commands remain absolute. The action chunk is interpolated to the configured model horizon.

## Target conditions

The overlay builder consumes aligned sidecars with a `manifest.json` and `episodes/<dataset>-episode-000000.npz` files. Each sidecar contains `target_valid`, `target_bbox_wrist`, `target_age` and `target_velocity` with the same frame count as its episode.

The resulting `target_condition` array has shape `[T,10]`:

```text
[valid, cx, cy, w, h, age_s, vx, vy, vw, vh]
```

Coordinates are normalized to the wrist image. Invalid rows are all zero. Missing sidecars produce NULL targets and are listed in `target_condition_overlay_summary.json`.

An overlay links existing arrays back to the source episodes. Keep the original dataset accessible, and account for those links when moving data to another machine. The overlay alone is not a self-contained copy of the dataset.

## Cached features

Use the same per-camera backbone weights as the initialization checkpoint when precomputing features. Cached training does not perform a new random RGB augmentation each time a sample is read. The hybrid encoder retains the raw-image path for rollout.

Datasets, annotations, calibration and pretrained weights are not included in this repository. Historical scripts for specific cloud exports are in `deploy/`; configure their storage locations separately if you use them.
