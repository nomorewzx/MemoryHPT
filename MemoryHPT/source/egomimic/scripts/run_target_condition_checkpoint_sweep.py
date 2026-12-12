#!/usr/bin/env python3
"""Evaluate and select checkpoints for the matched 332-episode experiments."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def _step(path: Path) -> int:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return int(checkpoint.get("global_step", -1))


def _run_evaluation(
    args: argparse.Namespace,
    checkpoint: Path,
    *,
    eval_root: Path,
    eval_manifest: Path,
    output: Path,
) -> dict[str, Any]:
    if output.is_file():
        value = json.loads(output.read_text(encoding="utf-8"))
        if Path(value["checkpoint"]).resolve() == checkpoint.resolve():
            return value
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(args.repo_root / "egomimic/scripts/evaluate_real_apricot_counterfactual.py"),
        "--target-checkpoint",
        str(checkpoint),
        "--base-checkpoint",
        str(args.base_checkpoint),
        "--train-zarr-root",
        str(args.train_zarr_root),
        "--valid-zarr-root",
        str(eval_root),
        "--train-manifest",
        str(args.train_manifest),
        "--valid-manifest",
        str(eval_manifest),
        "--output-json",
        str(output),
        "--urdf",
        str(args.urdf),
        "--max-calibration-clips",
        str(args.max_calibration_clips),
        "--calibration-samples-per-clip",
        str(args.calibration_samples_per_clip),
        "--max-eval-clips",
        str(args.max_eval_clips),
        "--eval-samples-per-clip",
        str(args.eval_samples_per_clip),
        "--max-invalid",
        str(args.max_invalid),
        "--seed",
        str(args.seed),
    ]
    subprocess.run(command, check=True, cwd=args.repo_root)
    return json.loads(output.read_text(encoding="utf-8"))


def _metrics(label: str, checkpoint: Path, result: dict[str, Any]) -> dict[str, Any]:
    paired = result["evaluation"]["paired"]
    clip = result["evaluation"]["clip_metrics"]
    invalid = result["target_invalid"]
    probe = result["probe"]["validation"]
    base_mse = float(invalid["metrics"]["base_mse"]["mean"])
    target_off_mse = float(invalid["metrics"]["target_off_mse"]["mean"])
    off_degradation = (target_off_mse - base_mse) / max(abs(base_mse), 1e-8)
    probe_valid = (
        float(probe["r2"]) >= 0.05
        and float(probe["positive_cosine_fraction_nontrivial"]) >= 0.55
    )
    direction_fraction = float(paired["positive_switch_projection_fraction"])
    a_beats_b = float(paired["a_beats_b_fraction"])
    a_over_b = float(paired["a_over_b_mse"]["mean"])
    direction_mean = float(clip["decoded_switch_projection"]["mean"])
    eligible = (
        a_beats_b >= 0.52
        and a_over_b >= 0.0
        and off_degradation <= 0.05
        and (not probe_valid or direction_fraction >= 0.50)
    )
    score = (
        (2.0 * direction_fraction if probe_valid else 0.0)
        + a_beats_b
        + math.tanh(a_over_b / max(abs(base_mse), 1e-8))
        - max(0.0, off_degradation)
    )
    return {
        "label": label,
        "checkpoint": str(checkpoint.resolve()),
        "step": _step(checkpoint),
        "eligible": eligible,
        "score": score,
        "probe_valid": probe_valid,
        "probe_r2": float(probe["r2"]),
        "a_beats_b_fraction": a_beats_b,
        "a_over_b_mse": a_over_b,
        "positive_switch_projection_fraction": direction_fraction,
        "decoded_switch_projection": direction_mean,
        "target_off_degradation_vs_base": off_degradation,
    }


def _selection_key(row: dict[str, Any]) -> tuple:
    return (
        int(row["eligible"]),
        float(row["score"]),
        float(row["positive_switch_projection_fraction"])
        if row["probe_valid"]
        else 0.0,
        float(row["a_beats_b_fraction"]),
        -float(row["target_off_degradation_vs_base"]),
    )


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Target-conditioned History8 Base checkpoint sweep",
        "",
        "Eligibility requires A to beat real B on the demonstrated action, no more "
        "than 5% target-off MSE degradation versus the original History8 Base, "
        "and positive A→B direction when the held-out FK probe is valid.",
        "",
        "| Run | Step | Eligible | A beats B | A-over-B MSE | Positive B direction | Off degradation |",
        "|---|---:|:---:|---:|---:|---:|---:|",
    ]
    for row in summary["valid_rows"]:
        lines.append(
            f"| {row['label']} | {row['step']} | {'yes' if row['eligible'] else 'no'} "
            f"| {row['a_beats_b_fraction']:.2%} | {row['a_over_b_mse']:.6f} "
            f"| {row['positive_switch_projection_fraction']:.2%} "
            f"| {row['target_off_degradation_vs_base']:.2%} |"
        )
    lines.extend(["", "## Selected per run", ""])
    for label, value in summary["selected"].items():
        lines.append(
            f"- {label}: step {value['valid']['step']} "
            f"(eligible={value['valid']['eligible']}), test A-beats-B "
            f"{value['test']['a_beats_b_fraction']:.2%}, test positive direction "
            f"{value['test']['positive_switch_projection_fraction']:.2%}, "
            f"test off degradation {value['test']['target_off_degradation_vs_base']:.2%}."
        )
    recommendation = summary["recommendation"]
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"Offline rollout candidate: **{recommendation['label']} step "
            f"{recommendation['test']['step']}**. This remains an offline proxy; "
            "causal target switching still requires robot rollout.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    valid_rows = []
    selected: dict[str, Any] = {}
    for label in ("control", "ranking"):
        checkpoint_dir = args.run_root / label / "checkpoints"
        checkpoints = []
        for path in checkpoint_dir.glob("step_*.ckpt"):
            step = _step(path)
            if step in args.steps:
                checkpoints.append((step, path))
        checkpoints.sort()
        missing = sorted(set(args.steps) - {step for step, _ in checkpoints})
        if missing:
            raise FileNotFoundError(f"{label} is missing checkpoint steps {missing}")
        label_rows = []
        for step, checkpoint in checkpoints:
            result = _run_evaluation(
                args,
                checkpoint,
                eval_root=args.valid_zarr_root,
                eval_manifest=args.valid_manifest,
                output=args.output_root / "valid" / label / f"step_{step}.json",
            )
            row = _metrics(label, checkpoint, result)
            valid_rows.append(row)
            label_rows.append(row)
        best = max(label_rows, key=_selection_key)
        test_result = _run_evaluation(
            args,
            Path(best["checkpoint"]),
            eval_root=args.test_zarr_root,
            eval_manifest=args.test_manifest,
            output=args.output_root / "test" / label / f"step_{best['step']}.json",
        )
        selected[label] = {
            "valid": best,
            "test": _metrics(label, Path(best["checkpoint"]), test_result),
        }

    recommendation_label = max(
        selected,
        key=lambda label: _selection_key(selected[label]["test"]),
    )
    summary = {
        "schema_version": "target-condition-history8-checkpoint-sweep-v1",
        "selection_policy": {
            "a_beats_b_min": 0.52,
            "a_over_b_mse_min": 0.0,
            "target_off_max_relative_degradation": 0.05,
            "direction_fraction_min_if_probe_valid": 0.50,
        },
        "valid_rows": sorted(valid_rows, key=lambda row: (row["label"], row["step"])),
        "selected": selected,
        "recommendation": {
            "label": recommendation_label,
            **selected[recommendation_label],
        },
    }
    json_path = args.output_root / "checkpoint_sweep_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output_root / "checkpoint_sweep_summary.md").write_text(
        _markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary["recommendation"], indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--train-zarr-root", type=Path, required=True)
    parser.add_argument("--valid-zarr-root", type=Path, required=True)
    parser.add_argument("--test-zarr-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--valid-manifest", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[1000, 2000, 5000, 10000, 15000, 20000, 30000, 42000],
    )
    parser.add_argument("--max-calibration-clips", type=int, default=128)
    parser.add_argument("--calibration-samples-per-clip", type=int, default=5)
    parser.add_argument("--max-eval-clips", type=int, default=64)
    parser.add_argument("--eval-samples-per-clip", type=int, default=3)
    parser.add_argument("--max-invalid", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260921)
    return parser.parse_args()


if __name__ == "__main__":
    main()
