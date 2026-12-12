"""Measure HPT query latency with and without the asynchronous live tracker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot.online_apricot_target_tracker import (
    OnlineTrackerConfig,
    ProcessOnlineTargetProducer,
)
from egomimic.robot.target_condition_visualization import (
    AsyncTargetOverlayRecorder,
    read_atomic_json,
)
from egomimic.robot.pingti_hpt_target_conditioned_receding_rollout import (
    TARGET_RAW_KEY,
    TargetConditionedPolicy,
)
from egomimic.robot.pingti_hpt_target_conditioned_receding_rollout_async_resnet import (
    TargetConditionedAsyncResNetPingtiHPTPolicy,
)
from egomimic.robot.so100_hpt_receding_rollout_async_resnet import AsyncResNetConfig
from egomimic.robot import pingti_hpt_target_conditioned_receding_rollout as target_rollout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--start-frame", type=int, default=60)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--query-frequency", type=int, default=8)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--with-tracker", action="store_true")
    parser.add_argument("--yolo-model", default=os.environ.get("MEMORYHPT_YOLO_WEIGHTS"))
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("MEMORYHPT_SAM2_WEIGHTS"))
    parser.add_argument("--tracker-idle", action="store_true")
    parser.add_argument("--tracker-device", default="cpu")
    parser.add_argument("--detector-device", default="cpu")
    parser.add_argument("--with-overlay", action="store_true")
    parser.add_argument("--async-resnet", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.with_tracker:
        for flag, value in (("--yolo-model", args.yolo_model), ("--sam2-checkpoint", args.sam2_checkpoint)):
            if not value or not Path(value).expanduser().is_file():
                parser.error(f"{flag} must point to an existing checkpoint with --with-tracker")
    return args


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(array.max()),
    }


def main() -> None:
    args = parse_args()
    capture = cv2.VideoCapture(str(Path(args.video).expanduser()))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {args.video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    ok, first_bgr = capture.read()
    if not ok:
        raise RuntimeError("Unable to read first benchmark frame")
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    policy_class = TargetConditionedPolicy
    if args.async_resnet:
        TargetConditionedAsyncResNetPingtiHPTPolicy.async_config = AsyncResNetConfig(
            queue_size=8,
            query_timeout_s=2.0,
            copy_images=False,
        )
        policy_class = TargetConditionedAsyncResNetPingtiHPTPolicy
    policy = policy_class(
        checkpoint=args.checkpoint,
        device=args.device,
        precision="fp32",
        action_horizon=None,
        bgr_to_rgb=False,
        action_representation="joint_query_delta",
        use_history_actions=False,
    )
    state = np.zeros(6, dtype=np.float32)
    extras: dict[str, np.ndarray] = {}
    for raw_key in policy.extra_raw_state_keys:
        if raw_key == TARGET_RAW_KEY:
            extras[raw_key] = np.zeros(10, dtype=np.float32)
        elif "joint_load" in raw_key:
            extras[raw_key] = np.zeros(6, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported benchmark proprio key: {raw_key}")
    for _ in range(policy.history_horizon):
        policy.record_observation(
            first_rgb, state, extras, wrist_image=first_rgb, timestamp=time.monotonic()
        )
    _ = policy.predict_from_history()
    policy.reset_history()

    producer = None
    snapshot_path = Path("/tmp/benchmark_apricot_target_snapshot.json")
    if args.with_tracker:
        config = OnlineTrackerConfig(
            snapshot_path=snapshot_path,
            yolo_model=Path(args.yolo_model).expanduser(),
            sam2_checkpoint=Path(args.sam2_checkpoint).expanduser(),
            sam2_image_size=512,
            device=args.tracker_device,
            detector_device=args.detector_device,
            query_frequency=args.query_frequency,
            gpu_slot_phases=tuple(range(1, max(2, args.query_frequency - 1))),
        )
        producer = ProcessOnlineTargetProducer(config)
        producer.start()
        target_rollout._ONLINE_TRACKER_INSTANCE = producer
    overlay = None
    if args.with_overlay:
        overlay = AsyncTargetOverlayRecorder(
            "/tmp/benchmark_apricot_target_overlay.mp4",
            "/tmp/benchmark_apricot_target_overlay.jsonl",
            fps=args.frequency,
            codec="mp4v",
            queue_size=8,
            every_n_steps=1,
            show_window=False,
            window_name="benchmark",
        )
        overlay.__enter__()

    capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    encode_ms: list[float] = []
    query_ms: list[float] = []
    loop_ms: list[float] = []
    missed_deadlines = 0
    period = 1.0 / args.frequency
    deadline = time.perf_counter()
    processed = 0
    snapshot_payload = None
    snapshot_mtime_ns = None
    try:
        while processed < args.frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            loop_start = time.perf_counter()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            policy.record_observation(
                frame_rgb,
                state,
                extras,
                wrist_image=frame_rgb,
                timestamp=time.monotonic(),
            )
            encode_ms.append((time.perf_counter() - started) * 1000.0)
            if producer is not None and not args.tracker_idle:
                producer.submit(processed, frame_rgb)
            if overlay is not None:
                snapshot_payload, snapshot_mtime_ns = read_atomic_json(
                    snapshot_path,
                    previous_mtime_ns=snapshot_mtime_ns,
                    previous_payload=snapshot_payload,
                )
                overlay.enqueue(
                    processed, frame_rgb, snapshot_payload, now_s=time.time()
                )
            if processed % args.query_frequency == 0:
                started = time.perf_counter()
                _ = policy.predict_from_history()
                query_ms.append((time.perf_counter() - started) * 1000.0)
            loop_ms.append((time.perf_counter() - loop_start) * 1000.0)
            processed += 1
            deadline += period
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                missed_deadlines += 1
    finally:
        capture.release()
        if producer is not None:
            producer.close()
            target_rollout._ONLINE_TRACKER_INSTANCE = None
        if overlay is not None:
            overlay.close()
        close_async = getattr(policy, "close_async", None)
        if callable(close_async):
            close_async()
    payload = {
        "with_tracker": bool(args.with_tracker),
        "tracker_idle": bool(args.tracker_idle),
        "with_overlay": bool(args.with_overlay),
        "async_resnet": bool(args.async_resnet),
        "frames": processed,
        "query_frequency": args.query_frequency,
        "frequency": args.frequency,
        "history_encode": _summary(encode_ms),
        "hpt_query": _summary(query_ms),
        "control_loop_work": _summary(loop_ms),
        "missed_deadlines": int(missed_deadlines),
        "tracker": None if producer is None else producer.summary(),
        "overlay": None if overlay is None else overlay.summary(),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
