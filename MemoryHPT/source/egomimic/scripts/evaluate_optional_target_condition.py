#!/usr/bin/env python3
"""Counterfactual offline evaluation for optional-target History-8 HPT Base.

For target-valid validation frames, the same observation is evaluated with the
annotated condition, target-off, and a deliberately wrong but valid bbox.  For
target-invalid frames, the target-conditioned policy in target-off mode is
compared with the original History-8 HPT Base checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.pl_utils.pl_data_utils import annotation_collate
from egomimic.pl_utils.pl_model import ModelWrapper
from egomimic.rldb.embodiment.so100 import So100SingleArm
from egomimic.rldb.filters import DatasetFilter
from egomimic.rldb.zarr.target_condition import (
    TARGET_CONDITION_KEY,
    TargetConditionedSo100SingleArm,
)
from egomimic.rldb.zarr.zarr_dataset_multi import LocalEpisodeResolver, MultiDataset


DOMAIN = "so100_singlearm"
ACTION_KEY = "actions_joint_query_delta"
PREDICTION_KEY = f"{DOMAIN}_{ACTION_KEY}"


def _clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in batch.items()
    }


def _wrong_condition(condition: torch.Tensor) -> torch.Tensor:
    wrong = condition.clone()
    wrong[..., 0] = 1.0
    # A half-frame translation is deterministic, stays normalized, and gives
    # a plausible alternative bbox without changing its size.
    wrong[..., 1] = torch.remainder(wrong[..., 1] + 0.5, 1.0)
    wrong[..., 2] = torch.remainder(wrong[..., 2] + 0.5, 1.0)
    wrong[..., 5:] = 0.0
    return wrong


def _predict(
    wrapper: ModelWrapper,
    raw_batch: dict[str, Any],
    condition: torch.Tensor | None,
    *,
    seed: int,
) -> torch.Tensor:
    variant = _clone_batch(raw_batch)
    if condition is not None:
        variant[TARGET_CONDITION_KEY] = condition.clone()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    processed = wrapper.model.process_batch_for_training({DOMAIN: variant})
    with torch.inference_mode():
        prediction = wrapper.model.forward_eval(processed)[PREDICTION_KEY]
    return prediction.detach().float().cpu()


def _mse(prediction: torch.Tensor, target: torch.Tensor, horizon: int) -> float:
    count = min(horizon, prediction.shape[1], target.shape[1])
    return float(torch.mean((prediction[:, :count] - target[:, :count]) ** 2))


def _mae_delta(left: torch.Tensor, right: torch.Tensor, horizon: int) -> float:
    count = min(horizon, left.shape[1], right.shape[1])
    return float(torch.mean(torch.abs(left[:, :count] - right[:, :count])))


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0, "mean": float("nan"), "median": float("nan")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
    }


def _paired_advantage(
    rows: list[dict[str, float]], *, reference: str, candidate: str
) -> dict[str, float | int]:
    """Positive values mean the candidate has lower MSE than reference."""
    deltas = np.asarray(
        [row[reference] - row[candidate] for row in rows], dtype=np.float64
    )
    if deltas.size == 0:
        return {"n": 0, "mean": float("nan")}
    std = float(deltas.std(ddof=1)) if deltas.size > 1 else 0.0
    half_width = 1.96 * std / np.sqrt(deltas.size)
    reference_mean = float(mean(row[reference] for row in rows))
    return {
        "n": int(deltas.size),
        "mean": float(deltas.mean()),
        "median": float(np.median(deltas)),
        "ci95_low": float(deltas.mean() - half_width),
        "ci95_high": float(deltas.mean() + half_width),
        "relative_mean": (
            float(deltas.mean() / reference_mean) if reference_mean else float("nan")
        ),
        "win_fraction": float(np.mean(deltas > 0.0)),
    }


def _assert_history8_base(wrapper: ModelWrapper, *, target_required: bool) -> None:
    policy = wrapper.model.nets["policy"]
    blocks = len(policy.trunk["trunk"].blocks)
    history = int(policy.temporal_memory.history_horizon)
    stems = policy.stems
    target_stem = f"{DOMAIN}_state_target_condition"
    if int(policy.embed_dim) != 256 or blocks != 16 or history != 8:
        raise ValueError(
            "Expected History8 HPT Base: "
            f"embed_dim={policy.embed_dim}, blocks={blocks}, history={history}"
        )
    if target_required != (target_stem in stems):
        raise ValueError(
            f"Unexpected target stem presence: required={target_required}, "
            f"present={target_stem in stems}"
        )


def _load_model(path: Path, device: torch.device, *, target_required: bool):
    wrapper = ModelWrapper.load_from_checkpoint(
        str(path), map_location="cpu", weights_only=False
    )
    wrapper = wrapper.to(device).eval()
    wrapper.model.device = device
    _assert_history8_base(wrapper, target_required=target_required)
    return wrapper


def _build_dataset(root: Path) -> MultiDataset:
    key_map = TargetConditionedSo100SingleArm.get_keymap(
        mode="joint_load_dual_camera",
        history_horizon=8,
        history_stride=1,
        history_modalities=["camera"],
        include_action_history=False,
    )
    transforms = So100SingleArm.get_transform_list(
        mode="joint_load_dual_camera",
        chunk_length=100,
        relative_joint_actions=True,
        include_action_history=False,
    )
    resolver = LocalEpisodeResolver(
        folder_path=root,
        key_map=key_map,
        transform_list=transforms,
    )
    return MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(
            ["lambda row: row.get('embodiment') == 'so100_singlearm'"]
        ),
        mode="valid",
        valid_ratio=0.2,
    )


def _stratified_indices(
    dataset: MultiDataset, *, max_valid: int, max_invalid: int, seed: int
) -> list[int]:
    """Choose target-valid/off frames without decoding every camera sample."""
    flags_by_dataset: dict[str, np.ndarray] = {}
    for name, child in dataset.datasets.items():
        flags_by_dataset[name] = np.asarray(
            child.episode_reader._store[TARGET_CONDITION_KEY][:, 0]
        ) >= 0.5

    valid: list[int] = []
    invalid: list[int] = []
    for global_index, (name, local_index) in enumerate(dataset.index_map):
        bucket = valid if flags_by_dataset[name][local_index] else invalid
        bucket.append(global_index)
    rng = np.random.default_rng(seed)
    rng.shuffle(valid)
    rng.shuffle(invalid)
    selected: list[int] = []
    for offset in range(max(max_valid, max_invalid)):
        if offset < min(max_valid, len(valid)):
            selected.append(valid[offset])
        if offset < min(max_invalid, len(invalid)):
            selected.append(invalid[offset])
    return selected


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this History8 HPT Base evaluation")
    device = torch.device(args.device)
    target_model = _load_model(args.target_checkpoint, device, target_required=True)
    base_model = _load_model(args.base_checkpoint, device, target_required=False)
    dataset = _build_dataset(args.zarr_root)
    selected_indices = _stratified_indices(
        dataset,
        max_valid=args.max_valid,
        max_invalid=args.max_invalid,
        seed=args.seed,
    )
    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=annotation_collate,
    )

    valid_rows: list[dict[str, float]] = []
    invalid_rows: list[dict[str, float]] = []
    for index, raw_batch in enumerate(loader):
        condition = raw_batch[TARGET_CONDITION_KEY]
        target_valid = bool(float(condition[0, 0]) >= 0.5)
        ground_truth = raw_batch[ACTION_KEY].float()
        seed = args.seed + index
        if target_valid:
            correct = _predict(target_model, raw_batch, condition, seed=seed)
            off = _predict(target_model, raw_batch, torch.zeros_like(condition), seed=seed)
            wrong = _predict(
                target_model, raw_batch, _wrong_condition(condition), seed=seed
            )
            valid_rows.append(
                {
                    "correct_mse": _mse(correct, ground_truth, args.horizon),
                    "off_mse": _mse(off, ground_truth, args.horizon),
                    "wrong_mse": _mse(wrong, ground_truth, args.horizon),
                    "correct_off_action_mae": _mae_delta(
                        correct, off, args.horizon
                    ),
                    "correct_wrong_action_mae": _mae_delta(
                        correct, wrong, args.horizon
                    ),
                }
            )
        else:
            off_condition = torch.zeros_like(condition)
            target_off = _predict(
                target_model, raw_batch, off_condition, seed=seed
            )
            base = _predict(base_model, raw_batch, None, seed=seed)
            invalid_rows.append(
                {
                    "target_off_mse": _mse(
                        target_off, ground_truth, args.horizon
                    ),
                    "base_mse": _mse(base, ground_truth, args.horizon),
                    "target_off_base_action_mae": _mae_delta(
                        target_off, base, args.horizon
                    ),
                }
            )

    valid_metrics = {
        key: _summary([row[key] for row in valid_rows])
        for key in valid_rows[0]
    } if valid_rows else {}
    invalid_metrics = {
        key: _summary([row[key] for row in invalid_rows])
        for key in invalid_rows[0]
    } if invalid_rows else {}
    correct_vs_off = _paired_advantage(
        valid_rows, reference="off_mse", candidate="correct_mse"
    )
    correct_vs_wrong = _paired_advantage(
        valid_rows, reference="wrong_mse", candidate="correct_mse"
    )
    target_off_vs_base = _paired_advantage(
        invalid_rows, reference="base_mse", candidate="target_off_mse"
    )

    result = {
        "experiment": "optional-target-history8-hpt-base-counterfactual-v1",
        "target_checkpoint": str(args.target_checkpoint.resolve()),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "zarr_root": str(args.zarr_root.resolve()),
        "architecture": {
            "variant": "HPT Base",
            "embed_dim": 256,
            "blocks": 16,
            "history_horizon": 8,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
        },
        "action_horizon_evaluated": args.horizon,
        "valid_frames": len(valid_rows),
        "invalid_frames": len(invalid_rows),
        "target_valid": valid_metrics,
        "target_invalid": invalid_metrics,
        "paired": {
            "correct_vs_off": correct_vs_off,
            "correct_vs_wrong": correct_vs_wrong,
            "target_off_vs_original_base": target_off_vs_base,
        },
        "per_sample": {
            "target_valid": valid_rows,
            "target_invalid": invalid_rows,
        },
    }
    return result


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    valid = result["target_valid"]
    invalid = result["target_invalid"]
    paired = result["paired"]
    lines = [
        "# Optional target condition offline evaluation",
        "",
        "- Model: History8 HPT Base (256 dim, 16 blocks)",
        f"- GPU: {result['runtime']['gpu']}",
        f"- Target-valid frames: {result['valid_frames']}",
        f"- Target-invalid frames: {result['invalid_frames']}",
        f"- Evaluated action horizon: {result['action_horizon_evaluated']}",
        "",
        "| Split / intervention | Mean action MSE |",
        "|---|---:|",
        f"| valid / correct target | {valid['correct_mse']['mean']:.8f} |",
        f"| valid / target off | {valid['off_mse']['mean']:.8f} |",
        f"| valid / wrong target | {valid['wrong_mse']['mean']:.8f} |",
        f"| invalid / target model off | {invalid['target_off_mse']['mean']:.8f} |",
        f"| invalid / original Base | {invalid['base_mse']['mean']:.8f} |",
        "",
        f"Correct target beats off on {paired['correct_vs_off']['win_fraction']:.1%} "
        "of paired target-valid frames.",
        f"Correct target beats wrong on {paired['correct_vs_wrong']['win_fraction']:.1%} "
        "of paired target-valid frames.",
        "",
        "The JSON next to this report contains per-sample values and action-sensitivity metrics.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--zarr-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--max-valid", type=int, default=32)
    parser.add_argument("--max-invalid", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    markdown = args.output_json.with_suffix(".md")
    _write_markdown(result, markdown)
    print(json.dumps({key: value for key, value in result.items() if key != "per_sample"}, indent=2))
    print(markdown)


if __name__ == "__main__":
    main()
