#!/usr/bin/env python3
"""Validate a completed episode-level ResNet18 feature cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import zarr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--expected-spatial-tokens", type=int, default=300)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    manifest_path = root / "_precomputed_resnet18_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    identity = manifest["cache"]
    if not identity.get("backbone_checkpoint_sha256"):
        raise ValueError("Cache identity has no backbone checkpoint SHA-256")

    episodes = sorted(path for path in root.iterdir() if path.name.endswith(".zarr"))
    if len(episodes) != args.expected_episodes:
        raise ValueError(
            f"Expected {args.expected_episodes} episodes, found {len(episodes)}"
        )

    total_frames = 0
    expected_tail = (1, args.expected_spatial_tokens, 512)
    for episode_path in episodes:
        group = zarr.open_group(str(episode_path), mode="r")
        metadata = dict(group.attrs)
        if metadata.get("precomputed_visual_features") != identity:
            raise ValueError(f"Cache identity mismatch: {episode_path}")
        frames = int(metadata["total_frames"])
        total_frames += frames
        for camera_key in ("images.front_1", "images.front_2"):
            array = group[camera_key]
            if array.shape != (frames, *expected_tail):
                raise ValueError(
                    f"Unexpected {camera_key} shape in {episode_path}: {array.shape}"
                )
            if np.dtype(array.dtype) != np.dtype(np.float16):
                raise ValueError(
                    f"Unexpected {camera_key} dtype in {episode_path}: {array.dtype}"
                )
        target_condition = group["target_condition"]
        if target_condition.shape != (frames, 10):
            raise ValueError(
                f"Unexpected target_condition shape in {episode_path}: "
                f"{target_condition.shape}"
            )

    if total_frames != args.expected_frames:
        raise ValueError(
            f"Expected {args.expected_frames} frames, found {total_frames}"
        )
    print(
        f"validated episodes={len(episodes)} frames={total_frames} "
        f"checkpoint_sha256={identity['backbone_checkpoint_sha256']}"
    )


if __name__ == "__main__":
    main()

