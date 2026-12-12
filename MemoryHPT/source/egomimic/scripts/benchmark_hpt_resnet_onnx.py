"""Benchmark the two exported HPT camera encoders with ONNX Runtime."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def stats(values: list[float]) -> dict[str, float]:
    values = sorted(values)
    return {
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "min": values[0],
        "max": values[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--save-io-dir", default=None)
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    root = Path(args.onnx_dir).expanduser()
    sessions = [
        ort.InferenceSession(
            str(root / f"{key}_{args.width}x{args.height}.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        for key in ("front_img_1", "front_img_2")
    ]

    rng = np.random.default_rng(0)
    image = rng.random((1, 3, args.height, args.width), dtype=np.float32)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, :, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, :, None, None]
    image = (image - mean) / std

    def run_pair() -> list[np.ndarray]:
        return [session.run(None, {"image": image})[0] for session in sessions]

    for _ in range(args.warmup):
        outputs = run_pair()
    times = []
    for _ in range(args.iters):
        started = time.perf_counter()
        outputs = run_pair()
        times.append((time.perf_counter() - started) * 1000.0)

    report = {
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "threads": args.threads,
        "image_shape": list(image.shape),
        "latency_two_encoders_ms": stats(times),
        "outputs": [
            {
                "shape": list(value.shape),
                "finite": bool(np.isfinite(value).all()),
                "mean": float(value.mean()),
                "std": float(value.std()),
            }
            for value in outputs
        ],
    }
    print(json.dumps(report, indent=2))
    if args.save_io_dir:
        io_dir = Path(args.save_io_dir).expanduser()
        io_dir.mkdir(parents=True, exist_ok=True)
        np.save(io_dir / "input.npy", image)
        for index, value in enumerate(outputs, start=1):
            np.save(io_dir / f"front_img_{index}_reference.npy", value)
    if args.json_out:
        output_path = Path(args.json_out).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
