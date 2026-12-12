#!/usr/bin/env python3
"""Build the fixed episode-disjoint Jujube target-condition experiment.

All source episodes are overlaid with the reviewed wrist target sidecars.  The
split is applied independently inside every source dataset by episode index:
0--7 train, 8 validation-ID, and 9 test-ID modulo ten.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.scripts.build_target_conditioned_zarr_overlay import build_overlay


EXPECTED_EPISODES = 426
EXPECTED_FRAMES = 680_903


def _identity(path: Path) -> tuple[str, int]:
    marker = "_episode_"
    if not path.name.endswith(".zarr") or marker not in path.name:
        raise ValueError(f"Unexpected episode path: {path}")
    dataset, suffix = path.name.removesuffix(".zarr").rsplit(marker, 1)
    return dataset, int(suffix)


def _split_name(episode_index: int) -> str:
    residue = episode_index % 10
    if residue <= 7:
        return "train"
    return "valid_id" if residue == 8 else "test_id"


def _replace_directory(path: Path, *, overwrite: bool) -> None:
    if path.exists() or path.is_symlink():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite")
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def _write_split(
    overlay_root: Path,
    output_root: Path,
    split: str,
    *,
    overwrite: bool,
) -> dict[str, Any]:
    selected = [
        path
        for path in sorted(overlay_root.glob("*.zarr"))
        if _split_name(_identity(path)[1]) == split
    ]
    _replace_directory(output_root, overwrite=overwrite)
    frames = 0
    target_frames = 0
    items = []
    for source in selected:
        os.symlink(source.resolve(), output_root / source.name, target_is_directory=True)
        import zarr

        group = zarr.open_group(str(source), mode="r")
        length = int(group.attrs.get("total_frames", group["obs_joint_pos"].shape[0]))
        target = int((group["target_condition"][:, 0] >= 0.5).sum())
        dataset, episode_index = _identity(source)
        frames += length
        target_frames += target
        items.append(
            {
                "episode": source.name,
                "dataset": dataset,
                "episode_index": episode_index,
                "frames": length,
                "target_frames": target,
            }
        )
    manifest = {
        "format": "jujube-target-condition-split-symlink-union-v1",
        "split": split,
        "episodes": len(selected),
        "frames": frames,
        "target_frames": target_frames,
        "items": items,
    }
    (output_root / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    overlay_root = output_root / "all_overlay"
    overlay = build_overlay(
        args.source_zarr_root,
        args.sidecar_root,
        overlay_root,
        overwrite=args.overwrite,
    )
    if (overlay["episodes"], overlay["frames"]) != (
        EXPECTED_EPISODES,
        EXPECTED_FRAMES,
    ):
        raise ValueError(
            "Full Jujube overlay mismatch: "
            f"episodes={overlay['episodes']} frames={overlay['frames']}; "
            f"expected episodes={EXPECTED_EPISODES} frames={EXPECTED_FRAMES}"
        )

    splits = {}
    for split in ("train", "valid_id", "test_id"):
        splits[split] = _write_split(
            overlay_root,
            output_root / split,
            split,
            overwrite=args.overwrite,
        )
    if sum(value["episodes"] for value in splits.values()) != EXPECTED_EPISODES:
        raise ValueError("Split episode count does not cover the full source dataset")
    if sum(value["frames"] for value in splits.values()) != EXPECTED_FRAMES:
        raise ValueError("Split frame count does not cover the full source dataset")

    result = {
        "schema_version": "jujube-target-condition-full-experiment-v1",
        "split_policy": {
            "train": "source episode_index modulo 10 in [0, 7]",
            "valid_id": "source episode_index modulo 10 == 8",
            "test_id": "source episode_index modulo 10 == 9",
            "episode_disjoint": True,
        },
        "overlay": overlay,
        "splits": splits,
    }
    (output_root / "experiment_manifest.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-zarr-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    value = prepare(parse_args())
    print(
        json.dumps(
            {
                name: {
                    "episodes": split["episodes"],
                    "frames": split["frames"],
                    "target_frames": split["target_frames"],
                }
                for name, split in value["splits"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
