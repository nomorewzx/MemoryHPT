#!/usr/bin/env python3
"""Build an independent Zarr dataset of frozen ResNet18 spatial features.

The source dataset is never modified.  Each output episode copies the
non-image arrays and replaces the configured JPEG camera arrays with
``[T, 1, S, 512]`` floating-point backbone features.  Completed episodes are
renamed atomically, so the command is safe to resume after interruption.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from egomimic.models.precomputed_visual_features import CachedResNet18Encoder
from egomimic.rldb.zarr.zarr_dataset_multi import ZarrDataset

FORMAT_VERSION = 1
DEFAULT_CAMERA_KEYS = ("images.front_1", "images.front_2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--camera-keys",
        nargs="+",
        default=list(DEFAULT_CAMERA_KEYS),
        help="JPEG Zarr keys to replace with cached spatial features.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--decode-workers", type=int, default=8)
    parser.add_argument("--chunk-frames", type=int, default=16)
    parser.add_argument(
        "--storage-dtype",
        choices=("float16", "float32"),
        default="float16",
    )
    parser.add_argument(
        "--weights",
        choices=("DEFAULT", "NONE"),
        default="DEFAULT",
        help="Use NONE only for pipeline tests; training caches should use DEFAULT.",
    )
    parser.add_argument(
        "--compute-dtype",
        choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
        help="CUDA autocast dtype used for backbone inference.",
    )
    parser.add_argument("--limit-episodes", type=int, default=None)
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=None,
        help="Testing only: truncate every output episode to this many frames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if input_root == output_root:
        raise ValueError("--output-root must differ from --input-root")
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input dataset root does not exist: {input_root}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.decode_workers < 1:
        raise ValueError("--decode-workers must be positive")
    if args.chunk_frames < 1:
        raise ValueError("--chunk-frames must be positive")
    if args.limit_episodes is not None and args.limit_episodes < 1:
        raise ValueError("--limit-episodes must be positive")
    if args.limit_frames is not None and args.limit_frames < 1:
        raise ValueError("--limit-frames must be positive")


def _decode_batch(values: np.ndarray, workers: int) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=workers) as executor:
        decoded = list(executor.map(ZarrDataset._decode_jpeg, values))
    return np.stack(decoded, axis=0)


def _autocast_context(device: torch.device, dtype_name: str):
    if device.type != "cuda" or dtype_name == "float32":
        return nullcontext()
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype_name]
    return torch.autocast(device_type="cuda", dtype=dtype)


def _safe_chunks(chunks: tuple[int, ...] | None, shape: tuple[int, ...]):
    if chunks is None:
        return None
    return tuple(
        max(1, min(int(chunk), int(size))) for chunk, size in zip(chunks, shape)
    )


def _copy_non_camera_arrays(
    source: zarr.Group,
    destination: zarr.Group,
    *,
    camera_keys: set[str],
    source_frames: int,
    output_frames: int,
) -> None:
    for key in source.array_keys():
        if key in camera_keys:
            continue
        source_array = source[key]
        if source_array.ndim > 0 and source_array.shape[0] == source_frames:
            data = np.asarray(source_array[:output_frames])
        else:
            data = np.asarray(source_array[:])
        if data.dtype.hasobject:
            raise TypeError(
                f"Cannot copy object array {key!r} automatically; "
                "extend the precompute writer for its Zarr codec first"
            )
        destination.create_array(
            key,
            data=data,
            chunks=_safe_chunks(source_array.chunks, data.shape),
        )


def _feature_metadata(
    source_metadata: dict[str, Any],
    *,
    camera_key: str,
    spatial_tokens: int,
    storage_dtype: str,
) -> dict[str, Any]:
    original = dict(source_metadata.get("features", {}).get(camera_key, {}))
    return {
        "dtype": storage_dtype,
        "shape": [1, int(spatial_tokens), 512],
        "names": ["feature_instance", "spatial_token", "channel"],
        "semantics": "ImageNet ResNet18 layer4 spatial backbone features",
        "source_image_feature": original,
    }


def _cache_identity(
    *,
    camera_keys: list[str],
    weights: str,
    storage_dtype: str,
    compute_dtype: str,
) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "backbone": "resnet18",
        "weights": weights,
        "camera_keys": list(camera_keys),
        "storage_dtype": storage_dtype,
        "compute_dtype": compute_dtype,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "online_image_augmentation": False,
    }


def _existing_episode_matches(
    episode_path: Path,
    expected_identity: dict[str, Any],
    expected_frames: int,
) -> bool:
    try:
        group = zarr.open_group(str(episode_path), mode="r")
        metadata = dict(group.attrs)
        actual = metadata.get("precomputed_visual_features")
        return (
            actual == expected_identity
            and int(metadata.get("total_frames", -1)) == expected_frames
        )
    except Exception:
        return False


def _validate_source_schemas(
    episodes: list[Path], camera_keys: list[str]
) -> dict[str, list[int]]:
    expected_shapes: dict[str, list[int]] = {}
    for episode_path in episodes:
        group = zarr.open_group(str(episode_path), mode="r")
        metadata = dict(group.attrs)
        features = metadata.get("features", {})
        for camera_key in camera_keys:
            if camera_key not in group:
                raise KeyError(
                    f"{episode_path.name} is missing camera array {camera_key!r}"
                )
            feature_metadata = features.get(camera_key, {})
            if feature_metadata.get("dtype") != "jpeg":
                raise ValueError(
                    f"{episode_path.name}:{camera_key} must be JPEG source data, "
                    f"got metadata {feature_metadata}"
                )
            image_shape = list(feature_metadata.get("shape", []))
            previous = expected_shapes.setdefault(camera_key, image_shape)
            if image_shape != previous:
                raise ValueError(
                    "All episodes must use one image resolution per camera. "
                    f"Expected {camera_key}={previous}, but "
                    f"{episode_path.name} has {image_shape}"
                )
    return expected_shapes


def _write_episode(
    source_path: Path,
    output_path: Path,
    *,
    encoder: CachedResNet18Encoder,
    device: torch.device,
    camera_keys: list[str],
    batch_size: int,
    decode_workers: int,
    chunk_frames: int,
    storage_dtype: str,
    compute_dtype: str,
    cache_identity: dict[str, Any],
    limit_frames: int | None,
) -> dict[str, Any]:
    source = zarr.open_group(str(source_path), mode="r")
    source_metadata = dict(source.attrs)
    source_frames = int(source_metadata["total_frames"])
    output_frames = (
        source_frames if limit_frames is None else min(source_frames, limit_frames)
    )
    missing = [key for key in camera_keys if key not in source]
    if missing:
        raise KeyError(f"{source_path.name} is missing camera arrays: {missing}")

    temp_path = output_path.with_name(f".{output_path.name}.incomplete")
    if temp_path.exists():
        shutil.rmtree(temp_path)
    destination = zarr.open_group(str(temp_path), mode="w", zarr_format=3)

    try:
        _copy_non_camera_arrays(
            source,
            destination,
            camera_keys=set(camera_keys),
            source_frames=source_frames,
            output_frames=output_frames,
        )

        feature_shapes: dict[str, list[int]] = {}
        for camera_key in camera_keys:
            destination_array = None
            for start in range(0, output_frames, batch_size):
                end = min(start + batch_size, output_frames)
                jpeg_values = np.asarray(source[camera_key][start:end])
                rgb = _decode_batch(jpeg_values, decode_workers)
                image_tensor = (
                    torch.from_numpy(rgb)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(dtype=torch.float32)
                    .div_(255.0)
                    .to(device, non_blocking=True)
                )
                with torch.inference_mode(), _autocast_context(device, compute_dtype):
                    features = encoder.extract_backbone_features(image_tensor)
                features_numpy = (
                    features.to(
                        dtype=torch.float16
                        if storage_dtype == "float16"
                        else torch.float32
                    )
                    .cpu()
                    .numpy()
                )

                if destination_array is None:
                    shape = (output_frames, *features_numpy.shape[1:])
                    chunks = (
                        min(chunk_frames, output_frames),
                        *features_numpy.shape[1:],
                    )
                    destination_array = destination.create_array(
                        camera_key,
                        shape=shape,
                        chunks=chunks,
                        dtype=features_numpy.dtype,
                    )
                    feature_shapes[camera_key] = list(shape[1:])
                destination_array[start:end] = features_numpy

        metadata = dict(source_metadata)
        metadata["total_frames"] = output_frames
        metadata["precomputed_visual_features"] = cache_identity
        features_metadata = dict(source_metadata.get("features", {}))
        for camera_key in camera_keys:
            features_metadata[camera_key] = _feature_metadata(
                source_metadata,
                camera_key=camera_key,
                spatial_tokens=feature_shapes[camera_key][-2],
                storage_dtype=storage_dtype,
            )
        metadata["features"] = features_metadata
        destination.attrs.update(metadata)

        # Close references before the atomic directory rename.
        del destination
        destination = None
        os.replace(temp_path, output_path)
    except BaseException:
        if destination is not None:
            del destination
        raise

    return {
        "episode": output_path.name,
        "frames": output_frames,
        "feature_shapes": feature_shapes,
    }


def main() -> None:
    args = parse_args()
    _validate_args(args)
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    episodes = sorted(
        path
        for path in input_root.iterdir()
        if path.is_dir() and path.name.endswith(".zarr")
    )
    if args.limit_episodes is not None:
        episodes = episodes[: args.limit_episodes]
    if not episodes:
        raise ValueError(f"No .zarr episodes found under {input_root}")
    source_image_shapes = _validate_source_schemas(episodes, args.camera_keys)
    print(f"source_image_shapes={source_image_shapes}")

    device = torch.device(args.device)
    weights = None if args.weights == "NONE" else "DEFAULT"
    encoder = CachedResNet18Encoder(weights=weights).to(device).eval()
    cache_identity = _cache_identity(
        camera_keys=args.camera_keys,
        weights=args.weights,
        storage_dtype=args.storage_dtype,
        compute_dtype=args.compute_dtype,
    )

    results = []
    started = time.perf_counter()
    for index, source_path in enumerate(episodes, start=1):
        output_path = output_root / source_path.name
        source_group = zarr.open_group(str(source_path), mode="r")
        source_frames = int(dict(source_group.attrs)["total_frames"])
        del source_group
        expected_frames = (
            source_frames
            if args.limit_frames is None
            else min(source_frames, args.limit_frames)
        )
        if output_path.exists():
            if args.overwrite:
                shutil.rmtree(output_path)
            elif _existing_episode_matches(
                output_path,
                cache_identity,
                expected_frames,
            ):
                print(f"[{index}/{len(episodes)}] skip complete {output_path.name}")
                continue
            else:
                raise FileExistsError(
                    f"Output episode exists but does not match this cache: {output_path}. "
                    "Use --overwrite only after verifying --output-root."
                )

        episode_started = time.perf_counter()
        result = _write_episode(
            source_path,
            output_path,
            encoder=encoder,
            device=device,
            camera_keys=args.camera_keys,
            batch_size=args.batch_size,
            decode_workers=args.decode_workers,
            chunk_frames=args.chunk_frames,
            storage_dtype=args.storage_dtype,
            compute_dtype=args.compute_dtype,
            cache_identity=cache_identity,
            limit_frames=args.limit_frames,
        )
        result["seconds"] = time.perf_counter() - episode_started
        results.append(result)
        print(
            f"[{index}/{len(episodes)}] wrote {output_path.name} "
            f"frames={result['frames']} seconds={result['seconds']:.1f}"
        )

    manifest = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "cache": cache_identity,
        "episodes_selected": len(episodes),
        "episodes_written": len(results),
        "total_seconds": time.perf_counter() - started,
        "results": results,
    }
    manifest_path = output_root / "_precomputed_resnet18_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()
