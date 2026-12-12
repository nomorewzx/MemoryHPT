#!/usr/bin/env python3
"""Evaluate target A -> real Apricot B counterfactuals for History-8 HPT Base.

The policy is queried on the same observation with three interventions:

* A: the human-reviewed demonstrated target;
* B: a different, same-frame real Apricot candidate;
* off: the optional target is absent.

Because an offline dataset cannot physically execute a counterfactual action,
the image-direction result is explicitly a calibrated proxy.  A ridge probe is
fit only on real training demonstrations, mapping gripper-frame FK motion to
the demonstrated target's image direction.  Its held-out validation quality is
reported before it is used to decode policy A/B actions.  This prevents action
differences alone from being mislabeled as motion toward B.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from egomimic.utils.forward_kinematics import RobotForwardKinematics


DOMAIN = "so100_singlearm"
ACTION_KEY = "actions_joint_query_delta"
STATE_KEY = "observations.state.joint_pos"
PREDICTION_KEY = f"{DOMAIN}_{ACTION_KEY}"
ARM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]


def _clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        for key, value in batch.items()
    }


def _assert_history8_base(wrapper: ModelWrapper, *, target_required: bool) -> None:
    policy = wrapper.model.nets["policy"]
    target_stem = f"{DOMAIN}_state_target_condition"
    if (
        int(policy.embed_dim) != 256
        or len(policy.trunk["trunk"].blocks) != 16
        or int(policy.temporal_memory.history_horizon) != 8
        or (target_stem in policy.stems) != target_required
    ):
        raise ValueError(
            "Checkpoint is not the expected History8 HPT Base variant: "
            f"target_required={target_required}"
        )


def _load_model(
    path: Path, device: torch.device, *, target_required: bool
) -> ModelWrapper:
    wrapper = ModelWrapper.load_from_checkpoint(
        str(path), map_location="cpu", weights_only=False
    )
    wrapper = wrapper.to(device).eval()
    wrapper.model.device = device
    _assert_history8_base(wrapper, target_required=target_required)
    return wrapper


def _build_dataset(root: Path) -> MultiDataset:
    resolver = LocalEpisodeResolver(
        folder_path=root,
        key_map=TargetConditionedSo100SingleArm.get_keymap(
            mode="joint_load_dual_camera",
            history_horizon=8,
            history_stride=1,
            history_modalities=["camera"],
            include_action_history=False,
        ),
        transform_list=So100SingleArm.get_transform_list(
            mode="joint_load_dual_camera",
            chunk_length=100,
            relative_joint_actions=True,
            include_action_history=False,
        ),
    )
    return MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(
            ["lambda row: row.get('embodiment') == 'so100_singlearm'"]
        ),
        mode="total",
        valid_ratio=0.0,
    )


def _index_map(dataset: MultiDataset) -> dict[tuple[str, int], int]:
    output: dict[tuple[str, int], int] = {}
    for global_index, (episode_name, frame) in enumerate(dataset.index_map):
        frame = int(frame)
        aliases = {episode_name}
        # Exported counterfactual manifests retain the LeRobot dataset prefix,
        # while the merged target-conditioned Zarr uses the shorter source id.
        # Accept both without rewriting the immutable annotation manifest.
        if "_episode_" in episode_name and not episode_name.startswith(
            "pingti-single-arm-pick-apricot-"
        ):
            aliases.add(f"pingti-single-arm-pick-apricot-{episode_name}")
        for alias in aliases:
            key = (alias, frame)
            previous = output.setdefault(key, global_index)
            if previous != global_index:
                raise ValueError(f"Ambiguous episode alias in dataset index: {key}")
    return output


def _sample_target_invalid_indices(
    dataset: MultiDataset, *, maximum: int, seed: int
) -> list[int]:
    invalid = []
    flags_by_episode = {
        name: np.asarray(child.episode_reader._store[TARGET_CONDITION_KEY][:, 0]) < 0.5
        for name, child in dataset.datasets.items()
    }
    for global_index, (name, frame) in enumerate(dataset.index_map):
        if flags_by_episode[name][int(frame)]:
            invalid.append(global_index)
    rng = np.random.default_rng(seed)
    rng.shuffle(invalid)
    return invalid[:maximum]


def _batch(dataset: MultiDataset, index: int) -> dict[str, Any]:
    return annotation_collate([dataset[index]])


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


def _condition(values: list[float], like: torch.Tensor) -> torch.Tensor:
    output = torch.as_tensor(values, dtype=like.dtype).reshape_as(like)
    return output


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    angle = math.acos(float(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-7:
        return np.zeros(3, dtype=np.float64)
    vector = np.asarray(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )
    denominator = 2.0 * math.sin(angle)
    if abs(denominator) < 1e-7:
        eigenvalues, eigenvectors = np.linalg.eig(rotation)
        axis = np.real(eigenvectors[:, np.argmin(np.abs(eigenvalues - 1.0))])
        axis /= max(np.linalg.norm(axis), 1e-12)
    else:
        axis = vector / denominator
    return axis * angle


class MotionFeatures:
    def __init__(self, urdf: Path, target_frame_name: str, horizon: int):
        self.kinematics = RobotForwardKinematics(
            urdf_path=str(urdf.expanduser().resolve()),
            target_frame_name=target_frame_name,
            joint_names=ARM_JOINT_NAMES,
        )
        self.horizon = int(horizon)

    def __call__(self, joint_state: np.ndarray, action: np.ndarray) -> np.ndarray:
        joint_state = np.asarray(joint_state, dtype=np.float64).reshape(-1)
        action = np.asarray(action, dtype=np.float64)
        step = min(self.horizon, len(action)) - 1
        if step < 0:
            raise ValueError("Empty action chunk")
        start = self.kinematics.forward_kinematics(joint_state[:5])
        future_joints = joint_state[:5] + action[step, :5]
        end = self.kinematics.forward_kinematics(future_joints)
        relative = np.linalg.inv(start) @ end
        return np.concatenate(
            [relative[:3, 3], _rotation_vector(relative[:3, :3])]
        ).astype(np.float64)


@dataclass
class RidgeProbe:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    ridge: float

    @classmethod
    def fit(cls, features: np.ndarray, targets: np.ndarray, ridge: float):
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale[scale < 1e-8] = 1.0
        standardized = (features - mean) / scale
        design = np.column_stack([standardized, np.ones(len(standardized))])
        penalty = np.eye(design.shape[1]) * float(ridge)
        penalty[-1, -1] = 0.0
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        return cls(mean=mean, scale=scale, weights=weights, ridge=float(ridge))

    def predict(self, features: np.ndarray) -> np.ndarray:
        array = np.atleast_2d(features).astype(np.float64)
        design = np.column_stack(
            [(array - self.mean) / self.scale, np.ones(len(array))]
        )
        return design @ self.weights


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm > 1e-10 else float("nan")


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray([value for value in values if np.isfinite(value)], dtype=np.float64)
    if not len(array):
        return {"n": 0, "mean": float("nan"), "median": float("nan")}
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    half_width = 1.96 * std / math.sqrt(len(array))
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std()),
        "ci95_low": float(array.mean() - half_width),
        "ci95_high": float(array.mean() + half_width),
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if value.get("schema_version") != "real-apricot-a-to-b-counterfactual-v1":
        raise ValueError(f"Unexpected manifest schema: {path}")
    return value


def _iter_selected_samples(
    manifest: dict[str, Any], *, max_clips: int | None, samples_per_clip: int
):
    clips = manifest["clips"][:max_clips]
    for clip_index, clip in enumerate(clips):
        samples = clip["samples"]
        if len(samples) <= samples_per_clip:
            indices = list(range(len(samples)))
        else:
            indices = np.linspace(0, len(samples) - 1, samples_per_clip).round().astype(int)
            indices = sorted(set(indices.tolist()))
        for sample_index in indices:
            yield clip_index, clip, sample_index, samples[sample_index]


def _ground_truth_probe_rows(
    dataset: MultiDataset,
    manifest: dict[str, Any],
    motion: MotionFeatures,
    *,
    grasp_reference: np.ndarray,
    max_clips: int | None,
    samples_per_clip: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    indices = _index_map(dataset)
    features = []
    targets = []
    metadata = []
    for clip_index, clip, _, sample in _iter_selected_samples(
        manifest, max_clips=max_clips, samples_per_clip=samples_per_clip
    ):
        key = (clip["episode_name"], int(sample["frame"]))
        if key not in indices:
            raise KeyError(f"Manifest sample not in dataset: {key}")
        raw = _batch(dataset, indices[key])
        state = raw[STATE_KEY][0].detach().cpu().numpy()
        action = raw[ACTION_KEY][0].detach().cpu().numpy()
        a = np.asarray(sample["target_a_condition"][1:3], dtype=np.float64)
        features.append(motion(state, action))
        targets.append(a - grasp_reference)
        metadata.append({"clip_index": clip_index, "key": key})
    return np.asarray(features), np.asarray(targets), metadata


def _probe_validation(
    probe: RidgeProbe, features: np.ndarray, targets: np.ndarray
) -> dict[str, Any]:
    prediction = probe.predict(features)
    errors = np.linalg.norm(prediction - targets, axis=1)
    cosines = [_cosine(left, right) for left, right in zip(prediction, targets)]
    nontrivial = np.linalg.norm(targets, axis=1) >= 0.03
    sign_x = np.sign(prediction[:, 0]) == np.sign(targets[:, 0])
    sign_y = np.sign(prediction[:, 1]) == np.sign(targets[:, 1])
    variance = float(np.sum((targets - targets.mean(axis=0)) ** 2))
    residual = float(np.sum((targets - prediction) ** 2))
    return {
        "samples": int(len(targets)),
        "rmse_normalized_pixels": float(np.sqrt(np.mean((prediction - targets) ** 2))),
        "vector_error": _summary(errors.tolist()),
        "cosine_nontrivial": _summary(
            [cosines[index] for index in np.flatnonzero(nontrivial)]
        ),
        "positive_cosine_fraction_nontrivial": float(
            np.mean(np.asarray(cosines)[nontrivial] > 0.0)
        )
        if np.any(nontrivial)
        else float("nan"),
        "x_sign_accuracy": float(np.mean(sign_x)),
        "y_sign_accuracy": float(np.mean(sign_y)),
        "r2": 1.0 - residual / variance if variance > 0.0 else float("nan"),
    }


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    wrapper = _load_model(args.target_checkpoint, device, target_required=True)
    base_wrapper = _load_model(
        args.base_checkpoint, device, target_required=False
    )
    train_dataset = _build_dataset(args.train_zarr_root)
    valid_dataset = _build_dataset(args.valid_zarr_root)
    train_manifest = _load_manifest(args.train_manifest)
    valid_manifest = _load_manifest(args.valid_manifest)
    motion = MotionFeatures(args.urdf, args.target_frame_name, args.kinematic_horizon)
    reference = np.asarray([args.grasp_x, args.grasp_y], dtype=np.float64)

    train_x, train_y, _ = _ground_truth_probe_rows(
        train_dataset,
        train_manifest,
        motion,
        grasp_reference=reference,
        max_clips=args.max_calibration_clips,
        samples_per_clip=args.calibration_samples_per_clip,
    )
    valid_x, valid_y, _ = _ground_truth_probe_rows(
        valid_dataset,
        valid_manifest,
        motion,
        grasp_reference=reference,
        max_clips=args.max_eval_clips,
        samples_per_clip=args.eval_samples_per_clip,
    )
    probe = RidgeProbe.fit(train_x, train_y, args.ridge)
    probe_validation = _probe_validation(probe, valid_x, valid_y)

    index = _index_map(valid_dataset)
    rows = []
    for ordinal, (clip_index, clip, sample_index, sample) in enumerate(
        _iter_selected_samples(
            valid_manifest,
            max_clips=args.max_eval_clips,
            samples_per_clip=args.eval_samples_per_clip,
        )
    ):
        key = (clip["episode_name"], int(sample["frame"]))
        raw = _batch(valid_dataset, index[key])
        like = raw[TARGET_CONDITION_KEY]
        condition_a = _condition(sample["target_a_condition"], like)
        condition_b = _condition(sample["target_b_condition"], like)
        condition_off = torch.zeros_like(like)
        seed = args.seed + ordinal
        prediction_a = _predict(wrapper, raw, condition_a, seed=seed)
        prediction_b = _predict(wrapper, raw, condition_b, seed=seed)
        prediction_off = _predict(wrapper, raw, condition_off, seed=seed)
        ground_truth = raw[ACTION_KEY].float().cpu()
        count = min(args.action_horizon, prediction_a.shape[1], ground_truth.shape[1])
        state = raw[STATE_KEY][0].detach().cpu().numpy()
        feature_a = motion(state, prediction_a[0].numpy())
        feature_b = motion(state, prediction_b[0].numpy())
        decoded_a = probe.predict(feature_a)[0]
        decoded_b = probe.predict(feature_b)[0]
        target_a = np.asarray(sample["target_a_condition"][1:3]) - reference
        target_b = np.asarray(sample["target_b_condition"][1:3]) - reference
        target_switch = target_b - target_a
        decoded_switch = decoded_b - decoded_a
        switch_norm_sq = float(np.dot(target_switch, target_switch))
        rows.append(
            {
                "clip_index": int(clip_index),
                "job_id": clip["job_id"],
                "episode_name": clip["episode_name"],
                "frame": int(sample["frame"]),
                "sample_index": int(sample_index),
                "mse_a": float(torch.mean((prediction_a[:, :count] - ground_truth[:, :count]) ** 2)),
                "mse_b": float(torch.mean((prediction_b[:, :count] - ground_truth[:, :count]) ** 2)),
                "mse_off": float(torch.mean((prediction_off[:, :count] - ground_truth[:, :count]) ** 2)),
                "action_mae_a_b": float(torch.mean(torch.abs(prediction_a[:, :count] - prediction_b[:, :count]))),
                "action_mae_a_off": float(torch.mean(torch.abs(prediction_a[:, :count] - prediction_off[:, :count]))),
                "target_switch_distance": float(np.linalg.norm(target_switch)),
                "decoded_switch_projection": float(np.dot(decoded_switch, target_switch) / switch_norm_sq)
                if switch_norm_sq > 1e-10
                else float("nan"),
                "decoded_switch_cosine": _cosine(decoded_switch, target_switch),
                "decoded_a_error_to_a": float(np.linalg.norm(decoded_a - target_a)),
                "decoded_b_error_to_b": float(np.linalg.norm(decoded_b - target_b)),
                "decoded_b_error_to_a": float(np.linalg.norm(decoded_b - target_a)),
                "b_decodes_closer_to_b_than_a": float(
                    np.linalg.norm(decoded_b - target_b) < np.linalg.norm(decoded_b - target_a)
                ),
                "decoded_a": decoded_a.tolist(),
                "decoded_b": decoded_b.tolist(),
                "target_a_offset": target_a.tolist(),
                "target_b_offset": target_b.tolist(),
                "fk_feature_a": feature_a.tolist(),
                "fk_feature_b": feature_b.tolist(),
            }
        )

    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, float) and key not in {"clip_index"}
    ]
    sample_metrics = {key: _summary([row[key] for row in rows]) for key in numeric_keys}
    by_clip: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_clip.setdefault(row["clip_index"], []).append(row)
    clip_rows = [
        {key: float(np.mean([row[key] for row in clip])) for key in numeric_keys}
        for clip in by_clip.values()
    ]
    clip_metrics = {
        key: _summary([row[key] for row in clip_rows]) for key in numeric_keys
    }
    advantages = {
        "a_over_b_mse": _summary([row["mse_b"] - row["mse_a"] for row in clip_rows]),
        "a_over_off_mse": _summary([row["mse_off"] - row["mse_a"] for row in clip_rows]),
        "a_beats_b_fraction": float(
            np.mean([row["mse_a"] < row["mse_b"] for row in clip_rows])
        ),
        "positive_switch_projection_fraction": float(
            np.mean([row["decoded_switch_projection"] > 0.0 for row in clip_rows])
        ),
        "positive_switch_cosine_fraction": float(
            np.mean([row["decoded_switch_cosine"] > 0.0 for row in clip_rows])
        ),
    }
    invalid_rows = []
    for offset, dataset_index in enumerate(
        _sample_target_invalid_indices(
            valid_dataset, maximum=args.max_invalid, seed=args.seed
        )
    ):
        raw = _batch(valid_dataset, dataset_index)
        zeros = torch.zeros_like(raw[TARGET_CONDITION_KEY])
        seed = args.seed + 1_000_000 + offset
        target_off = _predict(wrapper, raw, zeros, seed=seed)
        base = _predict(base_wrapper, raw, None, seed=seed)
        ground_truth = raw[ACTION_KEY].float().cpu()
        count = min(args.action_horizon, target_off.shape[1], ground_truth.shape[1])
        invalid_rows.append(
            {
                "target_off_mse": float(
                    torch.mean(
                        (target_off[:, :count] - ground_truth[:, :count]) ** 2
                    )
                ),
                "base_mse": float(
                    torch.mean((base[:, :count] - ground_truth[:, :count]) ** 2)
                ),
                "target_off_base_action_mae": float(
                    torch.mean(torch.abs(target_off[:, :count] - base[:, :count]))
                ),
            }
        )
    invalid_metrics = {
        key: _summary([row[key] for row in invalid_rows])
        for key in invalid_rows[0]
    }
    target_off_advantage = _summary(
        [row["base_mse"] - row["target_off_mse"] for row in invalid_rows]
    )
    return {
        "experiment": "real-apricot-a-to-b-counterfactual-v1",
        "interpretation": {
            "mse": "A is the demonstrated target; positive a_over_b means A better matches the recorded action.",
            "direction": "Calibrated offline FK-to-image proxy, not a physical counterfactual rollout.",
            "validity_gate": "Use direction metrics only if the held-out ground-truth probe validation is acceptable.",
        },
        "checkpoint": str(args.target_checkpoint.resolve()),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "train_zarr_root": str(args.train_zarr_root.resolve()),
        "valid_zarr_root": str(args.valid_zarr_root.resolve()),
        "train_manifest": str(args.train_manifest.resolve()),
        "valid_manifest": str(args.valid_manifest.resolve()),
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
        "probe": {
            "features": "current gripper-frame [translation, rotation-vector] at action endpoint",
            "target": f"bbox center minus grasp reference {[args.grasp_x, args.grasp_y]}",
            "kinematic_horizon": args.kinematic_horizon,
            "ridge": args.ridge,
            "train_samples": len(train_x),
            "validation": probe_validation,
        },
        "evaluation": {
            "clips": len(by_clip),
            "samples": len(rows),
            "action_horizon": args.action_horizon,
            "sample_metrics": sample_metrics,
            "clip_metrics": clip_metrics,
            "paired": advantages,
        },
        "target_invalid": {
            "frames": len(invalid_rows),
            "metrics": invalid_metrics,
            "target_off_over_base_mse": target_off_advantage,
            "target_off_beats_base_fraction": float(
                np.mean(
                    [row["target_off_mse"] < row["base_mse"] for row in invalid_rows]
                )
            ),
        },
        "per_sample": rows,
        "per_sample_target_invalid": invalid_rows,
    }


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    probe = result["probe"]["validation"]
    metrics = result["evaluation"]["clip_metrics"]
    paired = result["evaluation"]["paired"]
    target_invalid = result["target_invalid"]
    lines = [
        "# Real Apricot A→B counterfactual evaluation",
        "",
        f"- Checkpoint: `{result['checkpoint']}`",
        f"- GPU: {result['runtime']['gpu']}",
        f"- Clips / samples: {result['evaluation']['clips']} / {result['evaluation']['samples']}",
        "- B condition: another detector-observed Apricot in the same frame, not a shifted fake bbox",
        "",
        "## Direction-probe validity",
        "",
        "The direction probe is calibrated only with real training demonstrations and tested on held-out episodes.",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Held-out R² | {probe['r2']:.4f} |",
        f"| Held-out cosine (nontrivial) | {probe['cosine_nontrivial']['mean']:.4f} |",
        f"| Positive cosine fraction | {probe['positive_cosine_fraction_nontrivial']:.2%} |",
        f"| X/Y sign accuracy | {probe['x_sign_accuracy']:.2%} / {probe['y_sign_accuracy']:.2%} |",
        "",
        "## Policy result (clip-level)",
        "",
        "| Metric | Mean | 95% CI |",
        "|---|---:|---:|",
        f"| A→B action MAE | {metrics['action_mae_a_b']['mean']:.6f} | [{metrics['action_mae_a_b']['ci95_low']:.6f}, {metrics['action_mae_a_b']['ci95_high']:.6f}] |",
        f"| A-over-B action MSE advantage | {paired['a_over_b_mse']['mean']:.6f} | [{paired['a_over_b_mse']['ci95_low']:.6f}, {paired['a_over_b_mse']['ci95_high']:.6f}] |",
        f"| Decoded A→B switch projection | {metrics['decoded_switch_projection']['mean']:.4f} | [{metrics['decoded_switch_projection']['ci95_low']:.4f}, {metrics['decoded_switch_projection']['ci95_high']:.4f}] |",
        f"| Decoded A→B switch cosine | {metrics['decoded_switch_cosine']['mean']:.4f} | [{metrics['decoded_switch_cosine']['ci95_low']:.4f}, {metrics['decoded_switch_cosine']['ci95_high']:.4f}] |",
        "",
        f"A beats B against the demonstrated action in {paired['a_beats_b_fraction']:.2%} of clips.",
        f"The decoded action switch has positive projection toward B in {paired['positive_switch_projection_fraction']:.2%} of clips.",
        f"On {target_invalid['frames']} target-invalid frames, optional target-off beats the original Base action MSE in {target_invalid['target_off_beats_base_fraction']:.2%} of frames; mean paired advantage is {target_invalid['target_off_over_base_mse']['mean']:.6f}.",
        "",
        "Direction numbers are an offline kinematic proxy. They become interpretable only when the held-out probe validation above is strong; actual causal motion still requires a simulator or robot rollout.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-checkpoint", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--train-zarr-root", type=Path, required=True)
    parser.add_argument("--valid-zarr-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--valid-manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("/home/zxwang/repos/SO-ARM100/Simulation/SO101/so101_new_calib.urdf"),
    )
    parser.add_argument("--target-frame-name", default="gripper_frame_link")
    parser.add_argument("--kinematic-horizon", type=int, default=15)
    parser.add_argument("--action-horizon", type=int, default=30)
    parser.add_argument("--grasp-x", type=float, default=0.5)
    parser.add_argument("--grasp-y", type=float, default=0.78)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--max-calibration-clips", type=int, default=None)
    parser.add_argument("--calibration-samples-per-clip", type=int, default=5)
    parser.add_argument("--max-eval-clips", type=int, default=64)
    parser.add_argument("--eval-samples-per-clip", type=int, default=3)
    parser.add_argument("--max-invalid", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    markdown = args.output_json.with_suffix(".md")
    _write_markdown(result, markdown)
    print(
        json.dumps(
            {
                "probe": result["probe"],
                "evaluation": {
                    key: value
                    for key, value in result["evaluation"].items()
                    if key != "sample_metrics"
                },
                "target_invalid": result["target_invalid"],
            },
            indent=2,
        )
    )
    print(markdown)


if __name__ == "__main__":
    main()
