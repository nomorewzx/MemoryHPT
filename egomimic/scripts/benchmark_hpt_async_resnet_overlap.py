"""Measure how much RKNN ResNet latency can hide inside an action chunk."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


def summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "p50": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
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
        raise RuntimeError(f"init_runtime({path}) failed: {status}")
    return runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--io-dir", required=True)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--chunk-steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    root = Path(args.rknn_dir)
    image = np.ascontiguousarray(np.load(Path(args.io_dir) / "input.npy"))
    if image.ndim == 4 and image.shape[1] == 3:
        image = np.ascontiguousarray(image.transpose(0, 2, 3, 1))
    runtimes = [
        create_runtime(
            root / f"front_img_{index}_640x480_fp16.rknn",
            core,
        )
        for index, core in (
            (1, RKNNLite.NPU_CORE_0),
            (2, RKNNLite.NPU_CORE_1),
        )
    ]
    pair_executor = ThreadPoolExecutor(max_workers=2)
    background = ThreadPoolExecutor(max_workers=1)

    def encode_pair() -> None:
        futures = [
            pair_executor.submit(
                runtime.inference,
                inputs=[image],
                data_format=["nhwc"],
            )
            for runtime in runtimes
        ]
        for future in futures:
            future.result()

    try:
        for _ in range(args.warmup):
            encode_pair()
        raw_samples = []
        for _ in range(args.iters):
            started = time.perf_counter()
            encode_pair()
            raw_samples.append((time.perf_counter() - started) * 1000.0)

        chunk_ms = args.chunk_steps / args.frequency * 1000.0
        overlap = {}
        for lead_ticks in (1, 2, args.chunk_steps):
            waits = []
            overruns = []
            feature_ages = []
            for _ in range(args.warmup + args.iters):
                chunk_start = time.perf_counter()
                chunk_end = chunk_start + chunk_ms / 1000.0
                submit_at = chunk_end - lead_ticks / args.frequency
                remaining = submit_at - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                captured = time.perf_counter()
                future = background.submit(encode_pair)
                remaining = chunk_end - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                wait_start = time.perf_counter()
                future.result()
                ready = time.perf_counter()
                if _ >= args.warmup:
                    waits.append((ready - wait_start) * 1000.0)
                    overruns.append(max(0.0, (ready - chunk_end) * 1000.0))
                    feature_ages.append((ready - captured) * 1000.0)
            overlap[f"prefetch_{lead_ticks}_ticks_before_query"] = {
                "query_wait_ms": summary(waits),
                "chunk_overrun_ms": summary(overruns),
                "feature_age_at_ready_ms": summary(feature_ages),
            }
    finally:
        background.shutdown(wait=True)
        pair_executor.shutdown(wait=True)
        for runtime in runtimes:
            runtime.release()

    pair_stats = summary(raw_samples)
    report = {
        "frequency_hz": args.frequency,
        "chunk_steps": args.chunk_steps,
        "chunk_duration_ms": chunk_ms,
        "parallel_resnet_pair_ms": pair_stats,
        "max_sustainable_feature_rate_hz_p50": 1000.0 / pair_stats["p50"],
        "every_control_frame_required_rate_hz": args.frequency,
        "overlap": overlap,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
