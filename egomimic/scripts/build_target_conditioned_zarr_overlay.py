#!/usr/bin/env python3
"""Attach Apricot wrist-target sidecars to EgoVerse Zarr episodes.

The command creates lightweight overlay episodes: existing arrays are symlinked
and only target arrays plus updated Zarr metadata are written locally. An
optional real-A/real-B manifest adds sparse alternative-target rows for
hard-pair sampling and counterfactual ranking.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import zarr


TARGET_FIELDS = (
    "target_valid",
    "target_bbox_wrist",
    "target_age",
    "target_velocity",
)


def _open_group(path: Path, mode: str):
    try:
        return zarr.open_group(str(path), mode=mode, zarr_format=2)
    except TypeError:
        return zarr.open_group(str(path), mode=mode)


def _dataset_name(attrs: dict[str, Any]) -> str:
    source_path = attrs.get("source_dataset_path")
    if source_path:
        return Path(str(source_path)).name
    name = str(attrs.get("source_dataset_name", ""))
    if name.startswith("pingti-single-arm-pick-apricot-"):
        return name
    if name:
        return f"pingti-single-arm-pick-apricot-{name}"
    raise ValueError("Zarr episode has no source dataset identity")


def _sidecar_path(sidecar_root: Path, dataset: str, episode_index: int) -> Path:
    return sidecar_root / "episodes" / f"{dataset}-episode-{episode_index:06d}.npz"


def _load_condition(path: Path, length: int) -> np.ndarray:
    if not path.is_file():
        return np.zeros((length, 10), dtype=np.float32)
    with np.load(path, allow_pickle=False) as data:
        missing = [field for field in TARGET_FIELDS if field not in data]
        if missing:
            raise ValueError(f"{path} is missing fields {missing}")
        valid = np.asarray(data["target_valid"], dtype=np.float32).reshape(-1, 1)
        bbox = np.asarray(data["target_bbox_wrist"], dtype=np.float32)
        age = np.asarray(data["target_age"], dtype=np.float32).reshape(-1, 1)
        velocity = np.asarray(data["target_velocity"], dtype=np.float32)
    condition = np.concatenate((valid, bbox, age, velocity), axis=1)
    if condition.shape != (length, 10):
        raise ValueError(f"{path}: expected {(length, 10)}, got {condition.shape}")
    if not np.all(np.isfinite(condition)):
        raise ValueError(f"{path}: target condition contains NaN/Inf")
    if np.any(condition[valid[:, 0] < 0.5] != 0):
        raise ValueError(f"{path}: no-target rows must be exactly zero")
    return condition.astype(np.float32, copy=False)


def _load_counterfactual_manifest(
    path: Path | None,
    *,
    allowed_statuses: tuple[str, ...],
) -> dict[tuple[str, int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Index reviewed A/B samples by episode and frame."""
    if path is None:
        return {}
    value = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if value.get("schema_version") != "real-apricot-a-to-b-counterfactual-v1":
        raise ValueError(f"Unexpected counterfactual manifest schema: {path}")
    allowed = set(allowed_statuses)
    indexed: dict[tuple[str, int], dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for clip in value.get("clips", []):
        if allowed and str(clip.get("proposal_status")) not in allowed:
            continue
        episode_name = str(clip["episode_name"])
        episode_key = (episode_name, int(clip["episode_index"]))
        frames = indexed.setdefault(episode_key, {})
        for sample in clip.get("samples", []):
            frame = int(sample["frame"])
            if frame in frames:
                raise ValueError(
                    f"Duplicate counterfactual sample for {episode_name} frame {frame}"
                )
            a = np.asarray(sample["target_a_condition"], dtype=np.float32)
            b = np.asarray(sample["target_b_condition"], dtype=np.float32)
            if a.shape != (10,) or b.shape != (10,):
                raise ValueError(
                    f"Counterfactual condition must have shape (10,), got {a.shape}/{b.shape}"
                )
            if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
                raise ValueError(
                    f"Counterfactual condition contains NaN/Inf: {episode_name}:{frame}"
                )
            if a[0] < 0.5 or b[0] < 0.5:
                raise ValueError(
                    f"Counterfactual A and B must both be valid: {episode_name}:{frame}"
                )
            frames[frame] = (a, b)
    return indexed


def build_overlay(
    source_root: Path,
    sidecar_root: Path,
    output_root: Path,
    *,
    counterfactual_manifest: Path | None = None,
    counterfactual_statuses: tuple[str, ...] = ("accepted",),
    overwrite: bool = False,
) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    sidecar_root = sidecar_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if not (sidecar_root / "manifest.json").is_file():
        raise FileNotFoundError(sidecar_root / "manifest.json")
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f"{output_root} exists; pass --overwrite")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True)
    counterfactuals = _load_counterfactual_manifest(
        counterfactual_manifest,
        allowed_statuses=counterfactual_statuses,
    )

    episodes = []
    total_frames = 0
    target_frames = 0
    missing_sidecars = []
    pair_frames = 0
    for source_episode in sorted(source_root.glob("*.zarr")):
        source = _open_group(source_episode, "r")
        attrs = dict(source.attrs)
        length = int(attrs.get("total_frames", source["obs_joint_pos"].shape[0]))
        dataset = _dataset_name(attrs)
        episode_index = int(attrs["source_episode_index"])
        sidecar = _sidecar_path(sidecar_root, dataset, episode_index)
        condition = _load_condition(sidecar, length)
        alternative = np.zeros_like(condition)
        pair_valid = np.zeros((length, 1), dtype=np.float32)
        episode_name = f"{dataset}_episode_{episode_index:06d}"
        episode_pairs = counterfactuals.get((episode_name, episode_index), {})
        for frame, (manifest_a, manifest_b) in episode_pairs.items():
            if frame < 0 or frame >= length:
                raise ValueError(
                    f"Counterfactual frame out of range: {episode_name}:{frame}/{length}"
                )
            if not np.allclose(condition[frame], manifest_a, atol=1e-6, rtol=1e-6):
                max_error = float(np.max(np.abs(condition[frame] - manifest_a)))
                raise ValueError(
                    f"Counterfactual A disagrees with sidecar at {episode_name}:{frame}; "
                    f"max_abs_error={max_error}"
                )
            alternative[frame] = manifest_b
            pair_valid[frame, 0] = 1.0
        if not sidecar.is_file():
            missing_sidecars.append(f"{dataset}:{episode_index}")

        output_episode = output_root / source_episode.name
        output_episode.mkdir()
        output = _open_group(output_episode, "w")
        for key in sorted(source.array_keys()):
            os.symlink(source_episode / key, output_episode / key, target_is_directory=True)
        output.create_dataset(
            "target_condition",
            shape=condition.shape,
            chunks=(min(256, max(1, length)), 10),
            dtype="float32",
            fill_value=0,
        )
        output["target_condition"][:] = condition
        if counterfactual_manifest is not None:
            output.create_dataset(
                "target_condition_b",
                shape=alternative.shape,
                chunks=(min(256, max(1, length)), 10),
                dtype="float32",
                fill_value=0,
            )
            output["target_condition_b"][:] = alternative
            output.create_dataset(
                "target_pair_valid",
                shape=pair_valid.shape,
                chunks=(min(256, max(1, length)), 1),
                dtype="float32",
                fill_value=0,
            )
            output["target_pair_valid"][:] = pair_valid
        features = dict(attrs.get("features", {}))
        features["target_condition"] = {
            "dtype": "float32",
            "shape": [10],
            "names": [
                "target_valid",
                "cx",
                "cy",
                "w",
                "h",
                "age_s",
                "vx",
                "vy",
                "vw",
                "vh",
            ],
            "semantics": "optional wrist-camera target condition",
        }
        if counterfactual_manifest is not None:
            features["target_condition_b"] = {
                "dtype": "float32",
                "shape": [10],
                "names": features["target_condition"]["names"],
                "semantics": "different real Apricot in the same wrist-camera frame",
            }
            features["target_pair_valid"] = {
                "dtype": "float32",
                "shape": [1],
                "names": ["target_pair_valid"],
                "semantics": "1 iff target_condition_b is a reviewed hard alternative",
            }
        attrs.update(
            {
                "features": features,
                "source_zarr_path": str(source_episode),
                "target_condition_schema": "apricot-wrist-target-condition-v1",
                "target_condition_sidecar": str(sidecar),
                "target_counterfactual_manifest": (
                    str(counterfactual_manifest.expanduser().resolve())
                    if counterfactual_manifest is not None
                    else None
                ),
            }
        )
        output.attrs.update(attrs)
        episode_target_frames = int(np.count_nonzero(condition[:, 0] >= 0.5))
        total_frames += length
        target_frames += episode_target_frames
        episode_pair_frames = int(np.count_nonzero(pair_valid[:, 0] >= 0.5))
        pair_frames += episode_pair_frames
        episodes.append(
            {
                "episode": source_episode.name,
                "dataset": dataset,
                "episode_index": episode_index,
                "frames": length,
                "target_frames": episode_target_frames,
                "pair_frames": episode_pair_frames,
                "sidecar": str(sidecar) if sidecar.is_file() else None,
            }
        )

    if not episodes:
        raise ValueError(f"No .zarr episodes found under {source_root}")
    summary = {
        "format": "egoverse-target-condition-overlay-v1",
        "source_root": str(source_root),
        "sidecar_root": str(sidecar_root),
        "output_root": str(output_root),
        "episodes": len(episodes),
        "frames": total_frames,
        "target_frames": target_frames,
        "target_frame_fraction": target_frames / total_frames,
        "counterfactual_pair_frames": pair_frames,
        "counterfactual_statuses": list(counterfactual_statuses),
        "missing_sidecars": missing_sidecars,
        "items": episodes,
    }
    (output_root / "target_condition_overlay_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-zarr-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--counterfactual-manifest", type=Path)
    parser.add_argument(
        "--counterfactual-status",
        action="append",
        dest="counterfactual_statuses",
        default=None,
        help="Allowed proposal status; repeat to allow more than one (default: accepted)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            build_overlay(
                args.source_zarr_root,
                args.sidecar_root,
                args.output_root,
                counterfactual_manifest=args.counterfactual_manifest,
                counterfactual_statuses=tuple(
                    args.counterfactual_statuses or ("accepted",)
                ),
                overwrite=args.overwrite,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
