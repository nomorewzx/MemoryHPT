"""Benchmark static HPT Transformer RKNN components on RK3588."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


COMPONENTS = {
    "tokens-no-mask": (
        "hpt_history8_tokens_no_mask_fp16.rknn",
        "hpt_history8_tokens_no_mask_inputs.npz",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load"],
    ),
    "tokens": (
        "hpt_history8_tokens_fp16.rknn",
        "hpt_history8_tokens_inputs.npz",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load", "history_mask"],
    ),
    "trunk": ("hpt_trunk_fp16.rknn", "hpt_trunk_inputs.npz", ["tokens"]),
    "features": (
        "hpt_history8_features_fp16.rknn",
        "hpt_history8_features_inputs.npz",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load", "history_mask"],
    ),
    "flow-step": (
        "hpt_flow_step_fp16.rknn",
        "hpt_flow_step_inputs.npz",
        ["noisy_action", "timestep", "condition"],
    ),
}


def stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "p50": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "min": ordered[0],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", choices=tuple(COMPONENTS), required=True)
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--io-dir", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--repeats-per-iteration", type=int, default=1)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    model_name, io_name, input_names = COMPONENTS[args.component]
    model_path = Path(args.rknn_dir) / model_name
    io = np.load(Path(args.io_dir) / io_name)
    inputs = [np.ascontiguousarray(io[name]) for name in input_names]
    reference = np.asarray(io["output"])

    runtime = RKNNLite(verbose=False)
    status = runtime.load_rknn(str(model_path))
    if status != 0:
        raise RuntimeError(f"load_rknn failed: {status}")
    status = runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    if status != 0:
        raise RuntimeError(f"init_runtime failed: {status}")

    def run() -> np.ndarray:
        output = None
        for _ in range(args.repeats_per_iteration):
            output = runtime.inference(inputs=inputs)[0]
        return np.asarray(output)

    try:
        for _ in range(args.warmup):
            output = run()
        samples = []
        for _ in range(args.iters):
            started = time.perf_counter()
            output = run()
            samples.append((time.perf_counter() - started) * 1000.0)
    finally:
        runtime.release()

    output = output.reshape(reference.shape)
    error = np.abs(output.astype(np.float32) - reference.astype(np.float32))
    report = {
        "component": args.component,
        "model_bytes": model_path.stat().st_size,
        "input_shapes": {name: list(value.shape) for name, value in zip(input_names, inputs)},
        "output_shape": list(output.shape),
        "repeats_per_iteration": args.repeats_per_iteration,
        "latency_ms": stats(samples),
        "latency_per_call_ms": {
            key: value / args.repeats_per_iteration
            for key, value in stats(samples).items()
        },
        "validation": {
            "finite": bool(np.isfinite(output).all()),
            "max_abs": float(error.max()),
            "mean_abs": float(error.mean()),
            "reference_std": float(reference.std()),
            "output_std": float(output.std()),
        },
    }
    if args.component in ("tokens", "tokens-no-mask"):
        segments = {
            "action_tokens": (0, 64),
            "state_tokens": (64, 96),
            "current_camera_tokens": (96, 128),
            "temporal_memory_tokens": (128, 144),
        }
        report["token_segment_validation"] = {}
        for name, (start, stop) in segments.items():
            if start >= error.shape[1]:
                continue
            stop = min(stop, error.shape[1])
            segment_error = error[:, start:stop]
            report["token_segment_validation"][name] = {
                "max_abs": float(segment_error.max()),
                "mean_abs": float(segment_error.mean()),
            }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
