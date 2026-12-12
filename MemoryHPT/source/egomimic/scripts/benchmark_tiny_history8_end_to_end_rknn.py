"""Benchmark Tiny HPT History8 end to end with every RKNN context resident.

The benchmark covers two concurrent camera encoders, History8 token assembly,
the HPT trunk, and flow-matching Euler integration. Camera capture, image
resize/normalization, and robot I/O are intentionally excluded.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


def latency_summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def percentile(q: float) -> float:
        position = q * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "mean": statistics.fmean(ordered),
        "p50": percentile(0.5),
        "p90": percentile(0.9),
        "min": ordered[0],
        "max": ordered[-1],
    }


def create_runtime(path: Path, core_mask: int) -> RKNNLite:
    runtime = RKNNLite(verbose=False)
    status = runtime.load_rknn(str(path))
    if status != 0:
        raise RuntimeError(f"load_rknn({path}) failed: {status}")
    status = runtime.init_runtime(core_mask=core_mask)
    if status != 0:
        runtime.release()
        raise RuntimeError(f"init_runtime({path}) failed: {status}")
    return runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--io-dir", required=True)
    parser.add_argument("--steps", type=int, choices=(5, 10), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--json-out")
    args = parser.parse_args()

    rknn_dir = Path(args.rknn_dir)
    io_dir = Path(args.io_dir)
    image_nchw = np.load(io_dir / "input.npy").astype(np.float32)
    image_nhwc = np.ascontiguousarray(image_nchw.transpose(0, 2, 3, 1))

    token_io = np.load(io_dir / "hpt_history8_tokens_no_mask_inputs.npz")
    base_top_history = np.ascontiguousarray(token_io["front_img_1"])
    base_wrist_history = np.ascontiguousarray(token_io["front_img_2"])
    joint_pos = np.ascontiguousarray(token_io["joint_pos"])
    joint_load = np.ascontiguousarray(token_io["joint_load"])
    token_shape = tuple(token_io["output"].shape)

    flow_io = np.load(io_dir / "hpt_flow_step_inputs.npz")
    noise = np.ascontiguousarray(flow_io["noisy_action"].astype(np.float32))
    condition_shape = tuple(flow_io["condition"].shape)
    dt = np.float32(-1.0 / args.steps)

    top_runtime = create_runtime(
        rknn_dir / "front_img_1_640x480_fp16.rknn", RKNNLite.NPU_CORE_0
    )
    wrist_runtime = create_runtime(
        rknn_dir / "front_img_2_640x480_fp16.rknn", RKNNLite.NPU_CORE_1
    )
    token_runtime = create_runtime(
        rknn_dir / "hpt_history8_tokens_no_mask_fp16.rknn",
        RKNNLite.NPU_CORE_0_1_2,
    )
    trunk_runtime = create_runtime(
        rknn_dir / "hpt_trunk_fp16.rknn", RKNNLite.NPU_CORE_0_1_2
    )
    flow_runtime = create_runtime(
        rknn_dir / "hpt_flow_step_fp16.rknn", RKNNLite.NPU_CORE_0_1_2
    )
    runtimes = (
        top_runtime,
        wrist_runtime,
        token_runtime,
        trunk_runtime,
        flow_runtime,
    )
    pair_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tiny-camera")

    def encode_pair() -> tuple[np.ndarray, np.ndarray]:
        top_future = pair_pool.submit(
            top_runtime.inference, inputs=[image_nhwc], data_format=["nhwc"]
        )
        wrist_future = pair_pool.submit(
            wrist_runtime.inference, inputs=[image_nhwc], data_format=["nhwc"]
        )
        top = np.asarray(top_future.result()[0]).reshape(1, 1, 1, 16, 64)
        wrist = np.asarray(wrist_future.result()[0]).reshape(1, 1, 1, 16, 64)
        return top, wrist

    def policy(
        top_history: np.ndarray, wrist_history: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float]]:
        started = time.perf_counter()
        tokens = token_runtime.inference(
            inputs=[top_history, wrist_history, joint_pos, joint_load]
        )[0]
        after_tokens = time.perf_counter()
        condition = trunk_runtime.inference(
            inputs=[np.ascontiguousarray(np.asarray(tokens).reshape(token_shape))]
        )[0]
        after_trunk = time.perf_counter()
        condition = np.ascontiguousarray(
            np.asarray(condition).reshape(condition_shape)
        )
        action = noise.copy()
        timestep = np.ones((1,), dtype=np.float32)
        for _ in range(args.steps):
            velocity = flow_runtime.inference(
                inputs=[action, timestep, condition]
            )[0]
            action = np.ascontiguousarray(
                (action + dt * np.asarray(velocity).reshape(action.shape)).astype(
                    np.float32
                )
            )
            timestep = np.ascontiguousarray((timestep + dt).astype(np.float32))
        finished = time.perf_counter()
        return action, {
            "tokens": (after_tokens - started) * 1000.0,
            "trunk": (after_trunk - after_tokens) * 1000.0,
            "flow": (finished - after_trunk) * 1000.0,
            "policy": (finished - started) * 1000.0,
        }

    def sync_query() -> tuple[np.ndarray, dict[str, float]]:
        started = time.perf_counter()
        top, wrist = encode_pair()
        after_camera = time.perf_counter()
        top_history = base_top_history.copy()
        wrist_history = base_wrist_history.copy()
        top_history[:, -1:] = top
        wrist_history[:, -1:] = wrist
        action, parts = policy(top_history, wrist_history)
        finished = time.perf_counter()
        parts["camera_pair"] = (after_camera - started) * 1000.0
        parts["end_to_end"] = (finished - started) * 1000.0
        return action, parts

    samples = {
        name: []
        for name in (
            "camera_pair",
            "tokens",
            "trunk",
            "flow",
            "policy",
            "end_to_end",
        )
    }
    try:
        for _ in range(args.warmup):
            actual_action, _ = sync_query()
        for _ in range(args.iters):
            actual_action, parts = sync_query()
            for name, value in parts.items():
                samples[name].append(value)
    finally:
        pair_pool.shutdown(wait=True)
        for runtime in runtimes:
            runtime.release()

    report = {
        "architecture": "tiny_hpt_history8_dual_camera_base_fm_head",
        "steps": args.steps,
        "warmup": args.warmup,
        "iterations": args.iters,
        "scope": {
            "included": [
                "two concurrent TinyConv camera encoders",
                "History8 temporal token assembly",
                "HPT trunk",
                f"flow matching {args.steps}-step Euler integration",
            ],
            "excluded": [
                "camera capture",
                "image resize and normalization",
                "robot I/O",
            ],
            "all_rknn_contexts_resident_together": True,
        },
        "latency_ms": {
            name: latency_summary(values) for name, values in samples.items()
        },
        "output": {
            "finite": bool(np.isfinite(actual_action).all()),
            "mean": float(actual_action.mean()),
            "std": float(actual_action.std()),
        },
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
