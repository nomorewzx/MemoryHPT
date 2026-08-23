#!/usr/bin/env python3
"""Extract intervention-only EgoVerse training episodes from SO101 DAgger Zarrs.

Each contiguous takeover segment becomes one standard EgoVerse Zarr episode.
The output begins at the first intervention frame and ends at the last one, so
every frame and every command in the episode is human-labelled. No custom
training mask, sampler, or training-code change is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import zarr

from egomimic.rldb.zarr.zarr_writer import ZarrWriter
from egomimic.robot.pingti_replay_so101_dagger import (
    IMAGE_KEYS,
    SO101DaggerEpisode,
)
from egomimic.robot.so100_hpt_receding_rollout import decode_jpeg_value


DEFAULT_INPUT_ROOT = Path("logs/pingti_hpt/dagger_episodes")
DEFAULT_OUTPUT_ROOT = Path("logs/pingti_hpt/dagger_training_episodes")


@dataclass(frozen=True)
class ExtractionPlan:
    source_path: str
    output_path: str
    intervention_index: int
    source_intervention_start: int
    source_intervention_stop: int
    total_frames: int


def discover_sources(
    *,
    input_roots: list[str],
    input_zarrs: list[str],
    output_root: Path,
) -> list[Path]:
    candidates: list[Path] = []
    roots = [Path(value).expanduser() for value in input_roots]
    if not roots and not input_zarrs:
        roots = [DEFAULT_INPUT_ROOT]

    output_resolved = output_root.expanduser().resolve()
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Input root does not exist: {root}")
        candidates.extend(root.rglob("*.zarr"))
    candidates.extend(Path(value).expanduser() for value in input_zarrs)

    unique: dict[Path, Path] = {}
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved == output_resolved or resolved.is_relative_to(output_resolved):
            continue
        if ".inprogress-" in resolved.name:
            continue
        if not resolved.is_dir() or resolved.suffix != ".zarr":
            raise FileNotFoundError(f"Expected a complete .zarr directory: {resolved}")
        unique[resolved] = resolved
    if not unique:
        raise ValueError("No complete input DAgger .zarr episodes were found")
    return sorted(unique.values())


def make_plans(
    source: SO101DaggerEpisode,
    *,
    output_root: Path,
) -> list[ExtractionPlan]:
    plans: list[ExtractionPlan] = []
    for index, (intervention_start, intervention_stop) in enumerate(
        source.summary.intervention_segments
    ):
        output_name = f"{source.path.stem}_intervention_{index:03d}.zarr"
        plans.append(
            ExtractionPlan(
                source_path=str(source.path),
                output_path=str(output_root / output_name),
                intervention_index=index,
                source_intervention_start=intervention_start,
                source_intervention_stop=intervention_stop,
                total_frames=intervention_stop - intervention_start,
            )
        )
    return plans


def _jpeg_bytes(value: Any) -> bytes:
    if isinstance(value, np.void):
        value = value.item()
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if not isinstance(value, bytes):
        raise TypeError(f"Expected JPEG bytes, got {type(value).__name__}")
    return value


def _selected_arrays(
    source: SO101DaggerEpisode, plan: ExtractionPlan
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, list[int]]]]:
    start = plan.source_intervention_start
    stop = plan.source_intervention_stop
    source_features = source.attrs.get("features", {})
    numeric: dict[str, np.ndarray] = {}
    images: dict[str, tuple[np.ndarray, list[int]]] = {}

    for key in source.group.array_keys():
        feature = source_features.get(key, {})
        dtype = feature.get("dtype")
        if dtype == "json":
            raise ValueError(
                f"JSON feature {key!r} is not supported in DAgger extraction"
            )
        if dtype == "jpeg" or key in IMAGE_KEYS:
            encoded_raw = source.group[key][start:stop]
            encoded = np.empty((plan.total_frames,), dtype=object)
            for index, value in enumerate(encoded_raw):
                encoded[index] = _jpeg_bytes(value)
            image_shape = list(feature.get("shape", source.image(key, start).shape))
            images[key] = (encoded, image_shape)
        else:
            value = np.asarray(source.group[key][start:stop])
            if value.shape[0] != plan.total_frames:
                raise ValueError(
                    f"Feature {key!r} returned {value.shape[0]} frames; "
                    f"expected {plan.total_frames}"
                )
            numeric[key] = value

    intervention = np.asarray(numeric["intervention_mask"]).reshape(-1)
    expert = np.asarray(numeric["expert_action_available"]).reshape(-1)
    human = np.asarray(numeric["human_cmd_joint_pos"])
    if not np.all(intervention == 1) or not np.all(expert == 1):
        raise ValueError("Extracted interval contains a non-intervention frame")
    if not np.all(np.isfinite(human)):
        raise ValueError("Extracted interval contains a missing human action")

    if "source_frame_index" in numeric or "source_timestamp_s" in numeric:
        raise ValueError("Source episode already contains extraction provenance arrays")
    numeric["source_frame_index"] = np.arange(start, stop, dtype=np.int64)[:, None]
    numeric["frame_index"] = np.arange(plan.total_frames, dtype=np.int64)[:, None]

    timestamp = np.asarray(numeric["timestamp_s"], dtype=np.float64)
    numeric["source_timestamp_s"] = timestamp.copy()
    numeric["timestamp_s"] = timestamp - timestamp[0]
    return numeric, images


def _metadata_override(
    source: SO101DaggerEpisode, plan: ExtractionPlan
) -> dict[str, Any]:
    excluded = {
        "embodiment",
        "total_frames",
        "fps",
        "task_name",
        "task_description",
        "features",
        "collection_type",
    }
    metadata = {key: value for key, value in source.attrs.items() if key not in excluded}
    metadata.update(
        {
            "collection_type": "so101_dagger_intervention_training_episode",
            "source_collection_type": source.attrs.get("collection_type"),
            "source_episode": str(source.path),
            "source_episode_name": source.path.name,
            "source_intervention_index": plan.intervention_index,
            "source_frame_range": [
                plan.source_intervention_start,
                plan.source_intervention_stop,
            ],
            "all_frames_expert_labelled": True,
            "training_note": (
                "Intervention-only standard EgoVerse episode. Every frame has a "
                "human-labelled cmd_joint_pos and may be sampled by the unchanged "
                "training loader. End-of-episode action chunks use the loader's "
                "standard final-command padding."
            ),
        }
    )
    return metadata


def write_plan(
    source: SO101DaggerEpisode,
    plan: ExtractionPlan,
    *,
    skip_existing: bool,
) -> str:
    output_path = Path(plan.output_path)
    temporary_path = output_path.with_name(
        f"{output_path.name}.inprogress-{os.getpid()}"
    )
    if output_path.exists():
        if skip_existing:
            print(f"[dagger-extract] SKIP existing={output_path}")
            return "existing"
        raise FileExistsError(f"Refusing to overwrite existing output {output_path}")
    if temporary_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite incomplete extraction {temporary_path}"
        )

    numeric, images = _selected_arrays(source, plan)
    writer = ZarrWriter(
        episode_path=temporary_path,
        embodiment="so100_singlearm",
        fps=round(source.summary.fps),
        task_name=str(source.attrs.get("task_name", "pick_apricot")),
        task_description=str(source.attrs.get("task_description", "")),
        # Exact physical length; the normal training loader handles action
        # horizon padding at read time.
        chunk_timesteps=plan.total_frames,
    )
    writer.annotations = None
    writer.write(
        numeric_data=numeric,
        pre_encoded_image_data=images,
        metadata_override=_metadata_override(source, plan),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.rename(output_path)
    validate_output(output_path, plan)
    print(
        f"[dagger-extract] WROTE output={output_path} "
        f"expert_frames={plan.total_frames}"
    )
    return "written"


def validate_output(path: Path, plan: ExtractionPlan) -> None:
    group = zarr.open_group(str(path), mode="r")
    attrs = dict(group.attrs)
    if attrs.get("collection_type") != "so101_dagger_intervention_training_episode":
        raise ValueError(f"Invalid output collection_type in {path}")
    if not bool(attrs.get("all_frames_expert_labelled")):
        raise ValueError(f"Output {path} is not marked fully expert-labelled")
    if int(attrs.get("total_frames", -1)) != plan.total_frames:
        raise ValueError(f"Invalid total_frames metadata in {path}")

    required = (
        "obs_joint_pos",
        "obs_joint_load",
        "cmd_joint_pos",
        "human_cmd_joint_pos",
        "intervention_mask",
        "expert_action_available",
        "frame_index",
        "source_frame_index",
        *IMAGE_KEYS,
    )
    for key in required:
        if key not in group:
            raise KeyError(f"Output {path} is missing {key!r}")
        if group[key].shape[0] != plan.total_frames:
            raise ValueError(
                f"Output {path} {key!r} has {group[key].shape[0]} frames, "
                f"expected {plan.total_frames}"
            )

    intervention = np.asarray(group["intervention_mask"]).reshape(-1)
    expert = np.asarray(group["expert_action_available"]).reshape(-1)
    human = np.asarray(group["human_cmd_joint_pos"])
    if not np.all(intervention == 1) or not np.all(expert == 1):
        raise ValueError(f"Output {path} contains non-expert frames")
    if not np.all(np.isfinite(human)):
        raise ValueError(f"Output {path} contains missing human actions")
    if not np.array_equal(
        np.asarray(group["frame_index"]).reshape(-1),
        np.arange(plan.total_frames),
    ):
        raise ValueError(f"Output {path} frame_index is not local and contiguous")

    for key in IMAGE_KEYS:
        for index in {0, plan.total_frames // 2, plan.total_frames - 1}:
            decoded = decode_jpeg_value(group[key][index])
            if decoded.ndim != 3 or decoded.shape[-1] != 3:
                raise ValueError(f"Output {path} has invalid {key}[{index}]")


def write_manifest(output_root: Path, records: list[dict[str, Any]]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = output_root / f"extraction_manifest_{stamp}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest {path}")
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "outputs": records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        action="append",
        default=[],
        help=(
            "Root searched recursively for complete .zarr episodes. Repeatable; "
            f"defaults to {DEFAULT_INPUT_ROOT} when no input is supplied."
        ),
    )
    parser.add_argument(
        "--input-zarr",
        action="append",
        default=[],
        help="One exact DAgger .zarr path. Repeatable.",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    sources = discover_sources(
        input_roots=args.input_root,
        input_zarrs=args.input_zarr,
        output_root=output_root,
    )
    print(f"[dagger-extract] sources={len(sources)} output_root={output_root}")

    records: list[dict[str, Any]] = []
    for source_path in sources:
        source = SO101DaggerEpisode(source_path)
        for plan in make_plans(source, output_root=output_root):
            print(
                f"[dagger-extract] PLAN source={source.path.name} "
                f"intervention={plan.intervention_index} "
                f"source_frames=[{plan.source_intervention_start}, "
                f"{plan.source_intervention_stop}) "
                f"expert_frames={plan.total_frames}"
            )
            status = "dry_run" if args.dry_run else write_plan(
                source, plan, skip_existing=args.skip_existing
            )
            records.append({**asdict(plan), "status": status})

    if not records:
        raise ValueError("No intervention segments were found")
    if args.dry_run:
        print(f"[dagger-extract] DRY-RUN plans={len(records)}")
    else:
        manifest = write_manifest(output_root, records)
        print(f"[dagger-extract] manifest={manifest}")


if __name__ == "__main__":
    main()
