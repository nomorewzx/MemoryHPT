"""SO100 HPT rollout with asynchronous history-image ResNet encoding.

This is an independent entry point for an A/B comparison with
``so100_hpt_receding_rollout.py``.  It reuses the exact same rollout loop and
only replaces the temporal-history policy's observation-record operation:

* non-query steps enqueue the live observation without waiting for CUDA;
* one worker owns history image preprocessing and both ResNet encoders;
* a query waits for the latest submitted observation before running the
  unchanged synchronous TemporalMemory/HPT/FM forward pass.

Current-only checkpoints behave like the synchronous runner.  No motor is
enabled unless the inherited ``--enable-motors`` flag is explicitly supplied.
"""

from __future__ import annotations

import argparse
import queue
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import so100_hpt_receding_rollout as sync_rollout


SyncSO100HPTPolicy = sync_rollout.SO100HPTPolicy
_STOP = object()


@dataclass(frozen=True)
class AsyncResNetConfig:
    queue_size: int = 8
    query_timeout_s: float = 2.0
    copy_images: bool = False


@dataclass(frozen=True)
class ObservationPacket:
    sequence: int
    image: np.ndarray
    wrist_image: np.ndarray | None
    policy_state: np.ndarray
    extra_raw_states: dict[str, np.ndarray]
    timestamp: float


def _timing_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered))))
    return {
        "count": len(values),
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": ordered[p95_index],
        "max_ms": max(values),
    }


class AsyncObservationEncoder:
    """Bounded, non-blocking producer queue with one encoding worker."""

    def __init__(
        self,
        callback: Callable[[ObservationPacket], None],
        *,
        queue_size: int,
        worker_name: str = "so100-history-resnet-worker",
    ) -> None:
        if queue_size < 1:
            raise ValueError("async ResNet queue size must be positive")
        self._callback = callback
        self._queue: queue.Queue[ObservationPacket | object] = queue.Queue(
            maxsize=queue_size
        )
        self._condition = threading.Condition()
        self._thread = threading.Thread(
            target=self._worker,
            name=worker_name,
            daemon=True,
        )
        self._next_sequence = 0
        self._completed_sequence = -1
        self._closed = False
        self._error: BaseException | None = None

        self.submitted = 0
        self.encoded = 0
        self.dropped = 0
        self.max_queue_depth = 0
        self.encode_times_ms: list[float] = []
        self._thread.start()

    def submit(
        self,
        *,
        image: np.ndarray,
        wrist_image: np.ndarray | None,
        policy_state: np.ndarray,
        extra_raw_states: dict[str, np.ndarray],
        timestamp: float,
    ) -> int:
        self.raise_if_failed()
        if self._closed:
            raise RuntimeError("async ResNet worker is closed")

        sequence = self._next_sequence
        self._next_sequence += 1
        packet = ObservationPacket(
            sequence=sequence,
            image=image,
            wrist_image=wrist_image,
            policy_state=policy_state,
            extra_raw_states=extra_raw_states,
            timestamp=timestamp,
        )

        while True:
            try:
                self._queue.put_nowait(packet)
                break
            except queue.Full:
                # The control loop must never wait for the encoder.  Preserve
                # the newest observation and evict the oldest pending packet.
                try:
                    dropped = self._queue.get_nowait()
                except queue.Empty:
                    continue
                self._queue.task_done()
                if dropped is not _STOP:
                    self.dropped += 1

        self.submitted += 1
        self.max_queue_depth = max(self.max_queue_depth, self._queue.qsize())
        return sequence

    def wait_for(self, sequence: int, timeout_s: float) -> float:
        if sequence < 0:
            raise RuntimeError("No history observation has been submitted")
        start = time.perf_counter()
        deadline = start + timeout_s
        with self._condition:
            while self._completed_sequence < sequence and self._error is None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for async ResNet observation "
                        f"sequence={sequence}; completed={self._completed_sequence}, "
                        f"queue_depth={self._queue.qsize()}"
                    )
                self._condition.wait(timeout=remaining)
        self.raise_if_failed()
        return (time.perf_counter() - start) * 1000.0

    def raise_if_failed(self) -> None:
        with self._condition:
            error = self._error
        if error is not None:
            raise RuntimeError("async ResNet worker failed") from error

    def reset_metrics(self) -> None:
        self.submitted = 0
        self.encoded = 0
        self.dropped = 0
        self.max_queue_depth = 0
        self.encode_times_ms.clear()

    def summary(self) -> dict[str, Any]:
        with self._condition:
            error = None if self._error is None else repr(self._error)
            completed = self._completed_sequence
        return {
            "submitted": self.submitted,
            "encoded": self.encoded,
            "dropped": self.dropped,
            "max_queue_depth": self.max_queue_depth,
            "completed_sequence": completed,
            "queue_depth": self._queue.qsize(),
            "worker_error": error,
            "encode": _timing_summary(self.encode_times_ms),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Shutdown is outside the real-time control loop, so draining pending
        # observations is preferable to abandoning CUDA work mid-flight.
        self._queue.join()
        self._queue.put(_STOP)
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            raise RuntimeError("async ResNet worker did not stop within 5 seconds")
        self.raise_if_failed()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                return
            packet = item
            try:
                if self._error is None:
                    start = time.perf_counter()
                    self._callback(packet)
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    self.encode_times_ms.append(elapsed_ms)
                    self.encoded += 1
            except BaseException as exc:
                with self._condition:
                    if self._error is None:
                        self._error = exc
            finally:
                with self._condition:
                    self._completed_sequence = max(
                        self._completed_sequence,
                        packet.sequence,
                    )
                    self._condition.notify_all()
                self._queue.task_done()


class AsyncResNetSO100HPTPolicy(SyncSO100HPTPolicy):
    """Sync policy with only history-image encoding moved to a worker."""

    async_config = AsyncResNetConfig()
    live_instances: list["AsyncResNetSO100HPTPolicy"] = []
    history_encoder_name = "async-resnet-per-observation"
    log_prefix = "[so100-async-resnet]"
    worker_name = "so100-history-resnet-worker"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._async_encoder: AsyncObservationEncoder | None = None
        self._last_submitted_sequence = -1
        self._submit_times_ms: list[float] = []
        self._query_wait_times_ms: list[float] = []
        self._closed = False
        if self.uses_temporal_history:
            self._async_encoder = AsyncObservationEncoder(
                self._encode_packet,
                queue_size=self.async_config.queue_size,
                worker_name=self.worker_name,
            )
            print(
                f"{self.log_prefix} enabled "
                f"queue_size={self.async_config.queue_size} "
                f"query_timeout_s={self.async_config.query_timeout_s:.2f} "
                f"copy_images={self.async_config.copy_images}"
            )
        else:
            print(
                f"{self.log_prefix} checkpoint has no TemporalMemory; "
                "using unchanged current-only inference path"
            )
        self.live_instances.append(self)

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = np.asarray(image)
        if self.async_config.copy_images:
            return np.ascontiguousarray(image).copy()
        return image

    def record_observation(
        self,
        image: np.ndarray,
        policy_state: np.ndarray,
        extra_raw_states: dict[str, np.ndarray] | None = None,
        *,
        wrist_image: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> None:
        if not self.uses_temporal_history:
            return
        if self._async_encoder is None:
            raise RuntimeError("async ResNet worker is not initialized")

        start = time.perf_counter()
        state = np.asarray(policy_state, dtype=np.float32).copy()
        extras = {
            raw_key: np.asarray(value, dtype=np.float32).copy()
            for raw_key, value in (extra_raw_states or {}).items()
        }
        top = self._prepare_image(image)
        wrist = None if wrist_image is None else self._prepare_image(wrist_image)
        self._last_submitted_sequence = self._async_encoder.submit(
            image=top,
            wrist_image=wrist,
            policy_state=state,
            extra_raw_states=extras,
            timestamp=(time.monotonic() if timestamp is None else float(timestamp)),
        )
        self._submit_times_ms.append((time.perf_counter() - start) * 1000.0)

    def _encode_packet(self, packet: ObservationPacket) -> None:
        SyncSO100HPTPolicy.record_observation(
            self,
            packet.image,
            packet.policy_state,
            packet.extra_raw_states,
            wrist_image=packet.wrist_image,
            timestamp=packet.timestamp,
        )
        # PyTorch CUDA launches are asynchronous.  Do not advertise this packet
        # as ready until both ResNets have actually completed.
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def predict_from_history(self) -> np.ndarray:
        if self._async_encoder is None:
            return SyncSO100HPTPolicy.predict_from_history(self)
        dropped = self._async_encoder.dropped
        if dropped:
            raise RuntimeError(
                "Async ResNet queue dropped "
                f"{dropped} observation(s). Refusing to query with a "
                "temporally misaligned observation/action history; increase "
                "--async-resnet-queue-size or reduce the control frequency."
            )
        wait_ms = self._async_encoder.wait_for(
            self._last_submitted_sequence,
            self.async_config.query_timeout_s,
        )
        self._query_wait_times_ms.append(wait_ms)
        return SyncSO100HPTPolicy.predict_from_history(self)

    def reset_history(self) -> None:
        if self._async_encoder is not None and self._last_submitted_sequence >= 0:
            self._async_encoder.wait_for(
                self._last_submitted_sequence,
                self.async_config.query_timeout_s,
            )
        SyncSO100HPTPolicy.reset_history(self)
        self._last_submitted_sequence = -1
        self._submit_times_ms.clear()
        self._query_wait_times_ms.clear()
        if self._async_encoder is not None:
            self._async_encoder.reset_metrics()

    def async_summary(self) -> dict[str, Any]:
        worker = (
            self._async_encoder.summary()
            if self._async_encoder is not None
            else None
        )
        return {
            "enabled": self._async_encoder is not None,
            "copy_images": self.async_config.copy_images,
            "submit": _timing_summary(self._submit_times_ms),
            "query_wait": _timing_summary(self._query_wait_times_ms),
            "worker": worker,
        }

    def close_async(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._async_encoder is not None:
            self._async_encoder.close()
        print(f"{self.log_prefix} summary={self.async_summary()}")


def _async_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--async-resnet-queue-size",
        type=int,
        default=8,
        help="Pending observation capacity; the oldest pending frame is dropped if full.",
    )
    parser.add_argument(
        "--async-resnet-query-timeout-s",
        type=float,
        default=2.0,
        help="Maximum query-step wait for the latest ResNet features.",
    )
    parser.add_argument(
        "--async-resnet-copy-images",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Copy camera arrays before enqueue. Disabled by default because the "
            "current OpenCV/offline sources return replacement arrays rather than "
            "mutating an already returned frame."
        ),
    )
    parser.add_argument(
        "--async-resnet-benchmark-steps",
        type=int,
        default=0,
        help=(
            "Run a random-image policy benchmark for this many simulated control "
            "steps and exit without connecting cameras, motors, or a robot."
        ),
    )
    parser.add_argument(
        "--async-resnet-benchmark-warmup",
        type=int,
        default=3,
    )
    parser.add_argument("--help-async-resnet", action="store_true")
    return parser


def _split_args() -> tuple[argparse.Namespace, argparse.Namespace]:
    async_parser = _async_argument_parser()
    async_args, remaining = async_parser.parse_known_args()
    if async_args.help_async_resnet:
        async_parser.print_help()
        raise SystemExit(0)

    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        rollout_args = sync_rollout.parse_args()
    finally:
        sys.argv = original
    return rollout_args, async_args


def _extra_states_for_benchmark(
    policy: AsyncResNetSO100HPTPolicy,
) -> dict[str, np.ndarray]:
    extras = {}
    schematic = policy.wrapper.model.data_schematic
    for key_name, raw_key in policy.expected_raw_proprio_keys.items():
        if raw_key == policy.raw_state_key:
            continue
        shape = schematic.key_shape(key_name, policy.embodiment_id)
        if not shape:
            raise ValueError(f"Checkpoint does not expose shape for {key_name!r}")
        extras[raw_key] = np.zeros(int(shape[-1]), dtype=np.float32)
    return extras


def run_benchmark(
    args: argparse.Namespace,
    *,
    steps: int,
    warmup: int,
    policy_cls: type[AsyncResNetSO100HPTPolicy] = AsyncResNetSO100HPTPolicy,
    bgr_to_rgb: bool | None = None,
    log_prefix: str = "[so100-async-resnet-benchmark]",
) -> None:
    if steps < 1 or warmup < 0:
        raise ValueError("benchmark steps must be positive and warmup non-negative")
    if bgr_to_rgb is None:
        bgr_to_rgb = bool(args.bgr_to_rgb)
    policy = policy_cls(
        checkpoint=args.checkpoint,
        device=args.device,
        precision=args.precision,
        action_horizon=args.action_horizon,
        bgr_to_rgb=bgr_to_rgb,
        action_representation=args.action_representation,
        use_history_actions=args.use_history_actions,
    )
    try:
        if not policy.uses_temporal_history:
            raise ValueError(
                "--async-resnet-benchmark-steps requires a temporal-history checkpoint"
            )
        rng = np.random.default_rng(42)
        top = rng.integers(
            0,
            256,
            size=(args.camera_height, args.camera_width, 3),
            dtype=np.uint8,
        )
        wrist = (
            rng.integers(
                0,
                256,
                size=(args.camera_height, args.camera_width, 3),
                dtype=np.uint8,
            )
            if policy.requires_wrist_image
            else None
        )
        state = np.zeros(policy.action_dim, dtype=np.float32)
        extras = _extra_states_for_benchmark(policy)
        action = np.zeros(policy.action_dim, dtype=np.float32)

        for _ in range(warmup):
            policy.record_observation(
                top,
                state,
                extras,
                wrist_image=wrist,
            )
            _ = policy.predict_from_history()
            policy.record_executed_action(action)
        policy.reset_history()

        period_s = 1.0 / args.frequency
        next_deadline = time.perf_counter()
        active_step_ms: list[float] = []
        query_ms: list[float] = []
        deadline_misses = 0
        for step in range(steps):
            start = time.perf_counter()
            policy.record_observation(
                top,
                state,
                extras,
                wrist_image=wrist,
                timestamp=start,
            )
            if step % args.query_frequency == 0:
                query_start = time.perf_counter()
                _ = policy.predict_from_history()
                query_ms.append((time.perf_counter() - query_start) * 1000.0)
            policy.record_executed_action(action)
            active_step_ms.append((time.perf_counter() - start) * 1000.0)

            next_deadline += period_s
            remaining = next_deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                deadline_misses += 1
                next_deadline = time.perf_counter()

        policy._async_encoder.wait_for(  # type: ignore[union-attr]
            policy._last_submitted_sequence,
            policy.async_config.query_timeout_s,
        )
        print(
            f"{log_prefix} "
            f"steps={steps} frequency={args.frequency:.1f}Hz "
            f"query_frequency={args.query_frequency} "
            f"deadline_misses={deadline_misses} "
            f"active_step={_timing_summary(active_step_ms)} "
            f"query={_timing_summary(query_ms)} "
            f"async={policy.async_summary()}"
        )
    finally:
        policy.close_async()


def close_live_instances(
    policy_cls: type[AsyncResNetSO100HPTPolicy] = AsyncResNetSO100HPTPolicy,
) -> None:
    errors = []
    for policy in list(policy_cls.live_instances):
        try:
            policy.close_async()
        except BaseException as exc:
            errors.append(exc)
    policy_cls.live_instances.clear()
    if errors:
        raise RuntimeError("Failed to close async ResNet policy") from errors[0]


def main() -> None:
    args, async_args = _split_args()
    if async_args.async_resnet_query_timeout_s <= 0:
        raise ValueError("--async-resnet-query-timeout-s must be positive")
    AsyncResNetSO100HPTPolicy.async_config = AsyncResNetConfig(
        queue_size=async_args.async_resnet_queue_size,
        query_timeout_s=async_args.async_resnet_query_timeout_s,
        copy_images=async_args.async_resnet_copy_images,
    )

    if async_args.async_resnet_benchmark_steps:
        run_benchmark(
            args,
            steps=async_args.async_resnet_benchmark_steps,
            warmup=async_args.async_resnet_benchmark_warmup,
        )
        return

    original_policy = sync_rollout.SO100HPTPolicy
    sync_rollout.SO100HPTPolicy = AsyncResNetSO100HPTPolicy
    try:
        sync_rollout.run(args)
    finally:
        sync_rollout.SO100HPTPolicy = original_policy
        close_live_instances()


if __name__ == "__main__":
    main()
