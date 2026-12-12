"""Benchmark and validate the HPT Transformer + FM RKNN inference chain."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


SOURCE_MODELS = {
    "trunk": (
        "hpt_trunk_fp16.rknn",
        "hpt_trunk_inputs.npz",
        ["tokens"],
    ),
    "features": (
        "hpt_history8_features_fp16.rknn",
        "hpt_history8_features_inputs.npz",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load", "history_mask"],
    ),
}


def create_runtime(path: Path) -> RKNNLite:
    runtime = RKNNLite(verbose=False)
    status = runtime.load_rknn(str(path))
    if status != 0:
        raise RuntimeError(f"load_rknn({path}) failed: {status}")
    status = runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
    if status != 0:
        raise RuntimeError(f"init_runtime({path}) failed: {status}")
    return runtime


def latency_stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "mean": statistics.fmean(ordered),
        "p50": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "min": ordered[0],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition-source",
        choices=("reference", "trunk", "features", "tokens-no-mask"),
        required=True,
    )
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--io-dir", required=True)
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument(
        "--reference-action-bin",
        default=None,
        help=(
            "Optional raw float32 final action reference. When supplied, "
            "onnxruntime is not required on the target board."
        ),
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    rknn_dir = Path(args.rknn_dir)
    io_dir = Path(args.io_dir)
    flow_io = np.load(io_dir / "hpt_flow_step_inputs.npz")
    noise = np.ascontiguousarray(flow_io["noisy_action"].astype(np.float32))
    reference_condition = np.ascontiguousarray(flow_io["condition"].astype(np.float32))

    dt = np.float32(-1.0 / args.steps)

    if args.reference_action_bin:
        reference_action = np.fromfile(
            args.reference_action_bin, dtype=np.float32
        ).reshape(noise.shape)
    else:
        import onnxruntime as ort

        # ONNX Runtime supplies an FP32 reference for the entire Euler
        # integration, not merely for one velocity call.
        ort_session = ort.InferenceSession(
            str(Path(args.onnx_dir) / "hpt_flow_step.onnx"),
            providers=["CPUExecutionProvider"],
        )
        reference_action = noise.copy()
        timestep = np.ones((1,), dtype=np.float32)
        for _ in range(args.steps):
            velocity = ort_session.run(
                None,
                {
                    "noisy_action": reference_action,
                    "timestep": timestep,
                    "condition": reference_condition,
                },
            )[0]
            reference_action = reference_action + dt * velocity
            timestep = timestep + dt
    flow_runtime = create_runtime(rknn_dir / "hpt_flow_step_fp16.rknn")
    source_runtime = None
    post_source_runtime = None
    source_inputs = None
    source_output_shape = None
    if args.condition_source == "tokens-no-mask":
        source_io = np.load(io_dir / "hpt_history8_tokens_no_mask_inputs.npz")
        source_inputs = [
            np.ascontiguousarray(source_io[name])
            for name in ("front_img_1", "front_img_2", "joint_pos", "joint_load")
        ]
        source_output_shape = tuple(source_io["output"].shape)
        source_runtime = create_runtime(
            rknn_dir / "hpt_history8_tokens_no_mask_fp16.rknn"
        )
        post_source_runtime = create_runtime(rknn_dir / "hpt_trunk_fp16.rknn")
    elif args.condition_source != "reference":
        model_name, io_name, input_names = SOURCE_MODELS[args.condition_source]
        source_io = np.load(io_dir / io_name)
        source_inputs = [np.ascontiguousarray(source_io[name]) for name in input_names]
        source_runtime = create_runtime(rknn_dir / model_name)

    def npu_loop() -> np.ndarray:
        if source_runtime is None:
            condition = reference_condition
        else:
            condition = np.asarray(source_runtime.inference(inputs=source_inputs)[0])
            if post_source_runtime is not None:
                if source_output_shape is None:
                    raise RuntimeError("Token source output shape is unavailable")
                tokens = np.ascontiguousarray(condition.reshape(source_output_shape))
                condition = np.asarray(
                    post_source_runtime.inference(inputs=[tokens])[0]
                )
            condition = np.ascontiguousarray(condition.reshape(reference_condition.shape))
        action = noise.copy()
        timestep = np.ones((1,), dtype=np.float32)
        for _ in range(args.steps):
            velocity = flow_runtime.inference(
                inputs=[action, timestep, condition]
            )[0]
            action = action + dt * np.asarray(velocity).reshape(action.shape)
            action = np.ascontiguousarray(action.astype(np.float32))
            timestep = np.ascontiguousarray((timestep + dt).astype(np.float32))
        return action

    try:
        for _ in range(args.warmup):
            actual_action = npu_loop()
        samples = []
        for _ in range(args.iters):
            started = time.perf_counter()
            actual_action = npu_loop()
            samples.append((time.perf_counter() - started) * 1000.0)
    finally:
        flow_runtime.release()
        if source_runtime is not None:
            source_runtime.release()
        if post_source_runtime is not None:
            post_source_runtime.release()

    error = np.abs(actual_action.astype(np.float32) - reference_action.astype(np.float32))
    report = {
        "condition_source": args.condition_source,
        "steps": args.steps,
        "latency_ms": latency_stats(samples),
        "validation_final_action_vs_onnx_fp32": {
            "finite": bool(np.isfinite(actual_action).all()),
            "max_abs": float(error.max()),
            "mean_abs": float(error.mean()),
            "reference_std": float(reference_action.std()),
            "output_std": float(actual_action.std()),
        },
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
