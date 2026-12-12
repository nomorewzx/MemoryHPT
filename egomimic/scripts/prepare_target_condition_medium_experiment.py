#!/usr/bin/env python3
"""Prepare nested 13/52 train roots and one fixed 26-episode validation root.

The source convention is intentionally simple and reproducible for all 13
Apricot acquisition datasets:

* train13: episode 0 from every dataset;
* train52: episodes 0--3 from every dataset (contains train13);
* valid26: episodes 4--5 from every dataset (disjoint from both train roots).

Only symlink unions and lightweight target-condition overlays are created.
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


def _episode_identity(path: Path) -> tuple[str, int]:
    marker = "_episode_"
    if not path.name.endswith(".zarr") or marker not in path.name:
        raise ValueError(f"Unexpected episode name: {path.name}")
    dataset, suffix = path.name[: -len(".zarr")].rsplit(marker, 1)
    return dataset, int(suffix)


def _index(root: Path) -> dict[tuple[str, int], Path]:
    episodes = {}
    for path in sorted(root.expanduser().resolve().glob("*.zarr")):
        identity = _episode_identity(path)
        if identity in episodes:
            raise ValueError(f"Duplicate episode {identity} under {root}")
        episodes[identity] = path
    return episodes


def _replace_directory(path: Path, *, overwrite: bool) -> None:
    if path.exists() or path.is_symlink():
        if not overwrite:
            raise FileExistsError(f"{path} exists; pass --overwrite")
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    path.mkdir(parents=True)


def _create_union(
    output: Path,
    identities: list[tuple[str, int]],
    sources: dict[tuple[str, int], Path],
    *,
    overwrite: bool,
) -> dict[str, Any]:
    _replace_directory(output, overwrite=overwrite)
    missing = [identity for identity in identities if identity not in sources]
    if missing:
        raise FileNotFoundError(f"Missing source episodes: {missing}")
    for identity in identities:
        source = sources[identity].resolve()
        os.symlink(source, output / source.name, target_is_directory=True)
    manifest = {
        "format": "target-condition-fixed-split-symlink-union-v1",
        "episodes": len(identities),
        "items": [
            {"dataset": dataset, "episode_index": index, "source": str(sources[(dataset, index)])}
            for dataset, index in identities
        ],
    }
    (output / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    zero = _index(args.episode_zero_root)
    expanded = _index(args.episode_range_root)
    datasets = sorted(dataset for dataset, index in zero if index == 0)
    if len(datasets) != args.expected_datasets:
        raise ValueError(
            f"Expected {args.expected_datasets} episode-0 datasets, got {len(datasets)}"
        )
    sources = {**expanded, **zero}
    train13 = [(dataset, 0) for dataset in datasets]
    train52 = [(dataset, index) for dataset in datasets for index in range(4)]
    valid26 = [(dataset, index) for dataset in datasets for index in range(4, 6)]
    if set(train52) & set(valid26):
        raise AssertionError("Train and validation selections overlap")

    output = args.output_root.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    roots = {}
    for name, identities in (
        ("train13", train13),
        ("train52", train52),
        ("valid26", valid26),
    ):
        source_root = output / f"{name}_source"
        overlay_root = output / f"{name}_overlay"
        selection = _create_union(
            source_root, identities, sources, overwrite=args.overwrite
        )
        overlay = build_overlay(
            source_root,
            args.sidecar_root,
            overlay_root,
            overwrite=args.overwrite,
        )
        roots[name] = {
            "source_root": str(source_root),
            "overlay_root": str(overlay_root),
            "selection": selection,
            "overlay": overlay,
        }

    manifest = {
        "schema_version": "target-condition-medium-experiment-v1",
        "split_policy": {
            "train13": "episode 0 per acquisition dataset",
            "train52": "episodes 0-3 per acquisition dataset",
            "valid26": "episodes 4-5 per acquisition dataset",
            "validation_is_episode_disjoint": True,
            "validation_is_shared_across_train_scales": True,
        },
        "datasets": datasets,
        "roots": roots,
    }
    (output / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-zero-root", type=Path, required=True)
    parser.add_argument("--episode-range-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-datasets", type=int, default=13)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    manifest = prepare(parse_args())
    print(
        json.dumps(
            {
                name: {
                    "episodes": item["overlay"]["episodes"],
                    "frames": item["overlay"]["frames"],
                    "target_frames": item["overlay"]["target_frames"],
                }
                for name, item in manifest["roots"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
