#!/usr/bin/env python3
"""Prepare the fixed 332/37/35 Apricot target-condition experiment.

The 12 acquisition datasets are split within each dataset by source episode
index modulo 10: residues 0--7 train, 8 validation-ID, and 9 test-ID. The
script builds one lightweight target overlay and three symlink unions. Only
human-accepted real-A/real-B pairs are retained.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.scripts.build_target_conditioned_zarr_overlay import build_overlay


EXPECTED = {
    "train": (332, 480_189),
    "valid_id": (37, 52_658),
    "test_id": (35, 48_301),
}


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
    pair_frames = 0
    items = []
    for source in selected:
        os.symlink(source.resolve(), output_root / source.name, target_is_directory=True)
        import zarr

        group = zarr.open_group(str(source), mode="r")
        length = int(group.attrs.get("total_frames", group["obs_joint_pos"].shape[0]))
        target = int((group["target_condition"][:, 0] >= 0.5).sum())
        pair = int((group["target_pair_valid"][:, 0] >= 0.5).sum())
        dataset, episode_index = _identity(source)
        frames += length
        target_frames += target
        pair_frames += pair
        items.append(
            {
                "episode": source.name,
                "dataset": dataset,
                "episode_index": episode_index,
                "frames": length,
                "target_frames": target,
                "pair_frames": pair,
            }
        )
    expected_episodes, expected_frames = EXPECTED[split]
    if (len(selected), frames) != (expected_episodes, expected_frames):
        raise ValueError(
            f"{split} mismatch: got episodes={len(selected)}, frames={frames}; "
            f"expected episodes={expected_episodes}, frames={expected_frames}"
        )
    manifest = {
        "format": "target-condition-full-split-symlink-union-v1",
        "split": split,
        "episodes": len(selected),
        "frames": frames,
        "target_frames": target_frames,
        "pair_frames": pair_frames,
        "items": items,
    }
    (output_root / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _filter_counterfactual_manifest(
    source: dict[str, Any],
    split: str,
    output: Path,
    *,
    allowed_episodes: set[tuple[str, int]],
) -> dict[str, Any]:
    clips = [
        clip
        for clip in source["clips"]
        if clip.get("proposal_status") == "accepted"
        and _split_name(int(clip["episode_index"])) == split
        and (str(clip["dataset"]), int(clip["episode_index"])) in allowed_episodes
    ]
    result = dict(source)
    result["clips"] = clips
    result["summary"] = {
        "split": split,
        "clips": len(clips),
        "samples": sum(len(clip["samples"]) for clip in clips),
        "proposal_status": dict(Counter(clip["proposal_status"] for clip in clips)),
    }
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result["summary"]


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    overlay_root = output_root / "all_overlay"
    overlay = build_overlay(
        args.source_zarr_root,
        args.sidecar_root,
        overlay_root,
        counterfactual_manifest=args.counterfactual_manifest,
        counterfactual_statuses=("accepted",),
        overwrite=args.overwrite,
    )
    if (overlay["episodes"], overlay["frames"]) != (404, 581_148):
        raise ValueError(
            "Full overlay mismatch: "
            f"episodes={overlay['episodes']} frames={overlay['frames']}"
        )

    source_counterfactual = json.loads(
        args.counterfactual_manifest.expanduser().read_text(encoding="utf-8")
    )
    allowed_episodes = {
        (str(item["dataset"]), int(item["episode_index"]))
        for item in overlay["items"]
    }
    manifests_root = output_root / "counterfactual_manifests"
    _replace_directory(manifests_root, overwrite=args.overwrite)
    splits = {}
    for split in ("train", "valid_id", "test_id"):
        root = output_root / split
        selection = _write_split(
            overlay_root, root, split, overwrite=args.overwrite
        )
        counterfactual_path = manifests_root / f"{split}.json"
        counterfactual = _filter_counterfactual_manifest(
            source_counterfactual,
            split,
            counterfactual_path,
            allowed_episodes=allowed_episodes,
        )
        if selection["pair_frames"] != counterfactual["samples"]:
            raise ValueError(
                f"{split} pair count mismatch: overlay={selection['pair_frames']} "
                f"manifest={counterfactual['samples']}"
            )
        splits[split] = {
            "zarr_root": str(root),
            "selection": selection,
            "counterfactual_manifest": str(counterfactual_path),
            "counterfactual": counterfactual,
        }

    result = {
        "schema_version": "apricot-target-condition-full-experiment-v1",
        "split_policy": {
            "train": "source episode_index modulo 10 in [0, 7]",
            "valid_id": "source episode_index modulo 10 == 8",
            "test_id": "source episode_index modulo 10 == 9",
            "episode_disjoint": True,
            "ood_0819_excluded": True,
            "counterfactual_status": "accepted",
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
    parser.add_argument("--counterfactual-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    value = prepare(parse_args())
    print(
        json.dumps(
            {
                name: {
                    "episodes": split["selection"]["episodes"],
                    "frames": split["selection"]["frames"],
                    "target_frames": split["selection"]["target_frames"],
                    "pair_frames": split["selection"]["pair_frames"],
                }
                for name, split in value["splits"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
