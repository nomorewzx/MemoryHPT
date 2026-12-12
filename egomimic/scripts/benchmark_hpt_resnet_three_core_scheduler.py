"""Compare two- and three-core RK3588 scheduling for History8 ResNet features.

Inputs are already preprocessed NHWC tensors.  The streaming benchmark mimics
the final eight 30 Hz observations before a policy query and excludes cameras,
serial devices, motors, TemporalMemory, HPT, and flow matching.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rknnlite.api import RKNNLite


CAMERAS = ("top", "wrist")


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


def infer(runtime: Any, image: np.ndarray) -> np.ndarray:
    return np.asarray(
        runtime.inference(inputs=[image], data_format=["nhwc"])[0]
    ).copy()


class NoOpRuntime:
    def inference(self, **kwargs):
        del kwargs
        return [np.zeros((1,), dtype=np.float32)]


class StreamingSchedulerBenchmark:
    def __init__(
        self,
        *,
        top_core0: Any,
        wrist_core1: Any,
        top_core2: Any,
        wrist_core2: Any,
        images: list[np.ndarray],
        arrival_period_s: float,
    ) -> None:
        self.top_core0 = top_core0
        self.wrist_core1 = wrist_core1
        self.top_core2 = top_core2
        self.wrist_core2 = wrist_core2
        self.images = images
        self.arrival_period_s = arrival_period_s
        self._pair_pool = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="rknn-current-pair",
        )
        self._serial_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="rknn-current-packets",
        )
        self._lane_pool = ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix="rknn-core-lane",
        )

    def close(self) -> None:
        self._serial_pool.shutdown(wait=True)
        self._pair_pool.shutdown(wait=True)
        self._lane_pool.shutdown(wait=True)

    def _produce(
        self,
        submit_frame,
    ) -> tuple[float, float]:
        started = time.perf_counter()
        query_at = started
        for index, image in enumerate(self.images):
            if index:
                deadline = started + index * self.arrival_period_s
                remaining = deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
            submit_frame(index, image)
            query_at = time.perf_counter()
        return started, query_at

    def current_serial_pairs(self) -> tuple[dict[str, float], dict[str, list[np.ndarray]]]:
        packets: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue()
        outputs = {camera: [None] * len(self.images) for camera in CAMERAS}

        def worker() -> None:
            while True:
                item = packets.get()
                if item is None:
                    return
                index, image = item
                top_future = self._pair_pool.submit(infer, self.top_core0, image)
                wrist_future = self._pair_pool.submit(
                    infer, self.wrist_core1, image
                )
                outputs["top"][index] = top_future.result()
                outputs["wrist"][index] = wrist_future.result()

        worker_future = self._serial_pool.submit(worker)
        started, query_at = self._produce(
            lambda index, image: packets.put((index, image))
        )
        packets.put(None)
        worker_future.result()
        ready = time.perf_counter()
        return (
            {
                "window_total_ms": (ready - started) * 1000.0,
                "query_wait_ms": (ready - query_at) * 1000.0,
            },
            outputs,
        )

    def window_lanes(
        self,
        *,
        use_core2: bool,
    ) -> tuple[dict[str, float], dict[str, list[np.ndarray]]]:
        queues = {camera: deque() for camera in CAMERAS}
        condition = threading.Condition()
        producer_done = False
        outputs = {camera: [None] * len(self.images) for camera in CAMERAS}

        def take(camera: str):
            nonlocal producer_done
            with condition:
                while not queues[camera] and not producer_done:
                    condition.wait()
                if queues[camera]:
                    return queues[camera].popleft()
                return None

        def fixed_lane(camera: str, runtime: Any) -> None:
            while True:
                item = take(camera)
                if item is None:
                    return
                index, image = item
                outputs[camera][index] = infer(runtime, image)

        flex_tie_camera = "top"

        def flex_lane() -> None:
            nonlocal flex_tie_camera
            while True:
                with condition:
                    while not any(queues.values()) and not producer_done:
                        condition.wait()
                    if not any(queues.values()):
                        return
                    top_depth = len(queues["top"])
                    wrist_depth = len(queues["wrist"])
                    if top_depth == wrist_depth:
                        camera = flex_tie_camera
                        flex_tie_camera = (
                            "wrist" if flex_tie_camera == "top" else "top"
                        )
                    else:
                        camera = "top" if top_depth > wrist_depth else "wrist"
                    index, image = queues[camera].popleft()
                runtime = self.top_core2 if camera == "top" else self.wrist_core2
                outputs[camera][index] = infer(runtime, image)

        lane_futures = [
            self._lane_pool.submit(fixed_lane, "top", self.top_core0),
            self._lane_pool.submit(fixed_lane, "wrist", self.wrist_core1),
        ]
        if use_core2:
            lane_futures.append(self._lane_pool.submit(flex_lane))

        def submit_frame(index: int, image: np.ndarray) -> None:
            with condition:
                queues["top"].append((index, image))
                queues["wrist"].append((index, image))
                condition.notify_all()

        started, query_at = self._produce(submit_frame)
        with condition:
            producer_done = True
            condition.notify_all()
        for future in lane_futures:
            future.result()
        ready = time.perf_counter()
        if any(value is None for camera in CAMERAS for value in outputs[camera]):
            raise RuntimeError("Scheduler exited before every camera feature completed")
        return (
            {
                "window_total_ms": (ready - started) * 1000.0,
                "query_wait_ms": (ready - query_at) * 1000.0,
            },
            outputs,
        )


def compare_outputs(
    reference: dict[str, list[np.ndarray]],
    actual: dict[str, list[np.ndarray]],
) -> dict[str, float | bool]:
    deltas = []
    for camera in CAMERAS:
        for expected, value in zip(reference[camera], actual[camera]):
            deltas.append(
                np.abs(np.asarray(expected, dtype=np.float32) - value)
            )
    flat = np.concatenate([value.reshape(-1) for value in deltas])
    return {
        "finite": bool(np.isfinite(flat).all()),
        "mean_abs": float(flat.mean()),
        "max_abs": float(flat.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn-dir", required=True)
    parser.add_argument("--input-npy", required=True)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--noop-iters", type=int, default=100)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    if args.history < 1 or args.frequency <= 0:
        raise ValueError("history and frequency must be positive")

    image = np.ascontiguousarray(np.load(args.input_npy))
    if image.ndim == 4 and image.shape[1] == 3:
        image = np.ascontiguousarray(image.transpose(0, 2, 3, 1))
    if image.shape != (1, 480, 640, 3):
        raise ValueError(f"Expected input shape (1,480,640,3), got {image.shape}")
    images = [image for _ in range(args.history)]
    root = Path(args.rknn_dir)
    top_model = root / "front_img_1_640x480_fp16.rknn"
    wrist_model = root / "front_img_2_640x480_fp16.rknn"
    runtimes = {
        "top_core0": create_runtime(top_model, RKNNLite.NPU_CORE_0),
        "wrist_core1": create_runtime(wrist_model, RKNNLite.NPU_CORE_1),
        "top_core2": create_runtime(top_model, RKNNLite.NPU_CORE_2),
        "wrist_core2": create_runtime(wrist_model, RKNNLite.NPU_CORE_2),
    }
    benchmark = StreamingSchedulerBenchmark(
        **runtimes,
        images=images,
        arrival_period_s=1.0 / args.frequency,
    )
    modes = {
        "current_serial_pairs_2core": benchmark.current_serial_pairs,
        "window_lanes_2core": lambda: benchmark.window_lanes(use_core2=False),
        "window_lanes_3core": lambda: benchmark.window_lanes(use_core2=True),
    }
    samples = {
        name: {"window_total_ms": [], "query_wait_ms": []}
        for name in modes
    }
    last_outputs = {}
    try:
        for _ in range(args.warmup):
            for run in modes.values():
                run()
        names = list(modes)
        for iteration in range(args.iters):
            rotated = names[iteration % len(names) :] + names[: iteration % len(names)]
            for name in rotated:
                timing, outputs = modes[name]()
                for metric, value in timing.items():
                    samples[name][metric].append(value)
                last_outputs[name] = outputs

        no_op = NoOpRuntime()
        noop_benchmark = StreamingSchedulerBenchmark(
            top_core0=no_op,
            wrist_core1=no_op,
            top_core2=no_op,
            wrist_core2=no_op,
            images=images,
            arrival_period_s=0.0,
        )
        noop_samples = {"window_lanes_2core": [], "window_lanes_3core": []}
        try:
            for _ in range(args.noop_iters):
                for name, core2 in (
                    ("window_lanes_2core", False),
                    ("window_lanes_3core", True),
                ):
                    timing, _ = noop_benchmark.window_lanes(use_core2=core2)
                    noop_samples[name].append(timing["window_total_ms"])
        finally:
            noop_benchmark.close()

        summarized = {
            name: {
                metric: latency_summary(values)
                for metric, values in metrics.items()
            }
            for name, metrics in samples.items()
        }
        baseline_wait = summarized["current_serial_pairs_2core"]["query_wait_ms"]["p50"]
        dual_wait = summarized["window_lanes_2core"]["query_wait_ms"]["p50"]
        triple_wait = summarized["window_lanes_3core"]["query_wait_ms"]["p50"]
        report = {
            "workload": {
                "history_frames": args.history,
                "camera_jobs": args.history * 2,
                "frequency_hz": args.frequency,
                "arrival_span_ms": (args.history - 1) / args.frequency * 1000.0,
                "input_shape": list(image.shape),
            },
            "latency": summarized,
            "derived": {
                "dual_window_wait_speedup_vs_current": baseline_wait / dual_wait,
                "three_core_wait_speedup_vs_current": baseline_wait / triple_wait,
                "three_core_wait_speedup_vs_dual_window": dual_wait / triple_wait,
                "three_core_wait_saved_vs_current_ms": baseline_wait - triple_wait,
            },
            "scheduler_noop_window_ms": {
                name: latency_summary(values)
                for name, values in noop_samples.items()
            },
            "numeric": {
                "dual_window_vs_current": compare_outputs(
                    last_outputs["current_serial_pairs_2core"],
                    last_outputs["window_lanes_2core"],
                ),
                "three_core_vs_current": compare_outputs(
                    last_outputs["current_serial_pairs_2core"],
                    last_outputs["window_lanes_3core"],
                ),
            },
        }
        print(json.dumps(report, indent=2))
        if args.json_out:
            output_path = Path(args.json_out)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        benchmark.close()
        for runtime in runtimes.values():
            runtime.release()


if __name__ == "__main__":
    main()
