"""Benchmark two HPT camera encoders on RK3588 NPU with RKNNLite."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


def stats(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    return {
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "min": values[0],
        "max": values[-1],
    }


def create_runtime(model: Path, core_mask: int) -> RKNNLite:
    runtime = RKNNLite(verbose=False)
    status = runtime.load_rknn(str(model))
    if status != 0:
        raise RuntimeError(f"load_rknn({model}) failed: {status}")
    status = runtime.init_runtime(core_mask=core_mask)
    if status != 0:
        raise RuntimeError(f"init_runtime({model}) failed: {status}")
    return runtime


def inference(runtime: RKNNLite, image: np.ndarray) -> np.ndarray:
    return runtime.inference(inputs=[image], data_format=["nchw"])[0]


def measure(fn, warmup: int, iters: int) -> tuple[dict[str, float], object]:
    result = None
    for _ in range(warmup):
        result = fn()
    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return stats(samples), result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--io-dir", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    root = Path(args.rknn_dir).expanduser()
    models = [
        root / f"front_img_{index}_{args.width}x{args.height}_fp16.rknn"
        for index in (1, 2)
    ]
    io_dir = Path(args.io_dir).expanduser()
    image = np.load(io_dir / "input.npy")
    references = [
        np.load(io_dir / f"front_img_{index}_reference.npy")
        for index in (1, 2)
    ]

    all_core_runtimes = [
        create_runtime(model, RKNNLite.NPU_CORE_0_1_2) for model in models
    ]

    def run_sequential_all_cores() -> list[np.ndarray]:
        return [inference(runtime, image) for runtime in all_core_runtimes]

    sequential_stats, sequential_outputs = measure(
        run_sequential_all_cores, args.warmup, args.iters
    )
    for runtime in all_core_runtimes:
        runtime.release()

    split_core_runtimes = [
        create_runtime(models[0], RKNNLite.NPU_CORE_0),
        create_runtime(models[1], RKNNLite.NPU_CORE_1),
    ]
    executor = ThreadPoolExecutor(max_workers=2)

    def run_parallel_split_cores() -> list[np.ndarray]:
        futures = [
            executor.submit(inference, runtime, image)
            for runtime in split_core_runtimes
        ]
        return [future.result() for future in futures]

    try:
        parallel_stats, parallel_outputs = measure(
            run_parallel_split_cores, args.warmup, args.iters
        )
    finally:
        executor.shutdown(wait=True)
        for runtime in split_core_runtimes:
            runtime.release()

    validation = []
    for reference, actual in zip(references, parallel_outputs):
        actual = np.asarray(actual).reshape(reference.shape)
        error = np.abs(actual.astype(np.float32) - reference.astype(np.float32))
        validation.append(
            {
                "shape": list(actual.shape),
                "dtype": str(actual.dtype),
                "finite": bool(np.isfinite(actual).all()),
                "max_abs": float(error.max()),
                "mean_abs": float(error.mean()),
                "reference_std": float(reference.std()),
                "actual_std": float(actual.std()),
            }
        )

    report = {
        "image_shape": list(image.shape),
        "models": [str(model) for model in models],
        "latency_two_encoders_ms": {
            "sequential_each_all_cores": sequential_stats,
            "parallel_one_core_each": parallel_stats,
        },
        "validation_vs_onnx_fp32": validation,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
