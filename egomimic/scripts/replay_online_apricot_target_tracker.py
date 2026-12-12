"""Causally replay the live Apricot tracker on a recorded wrist video."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot.online_apricot_target_tracker import (
    CausalApricotTracker,
    FramePacket,
    OnlineTrackerConfig,
    StreamingSam2Tiny,
    YoloWorldApricotDetector,
)
from egomimic.robot.target_condition_visualization import draw_target_tracker_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--overlay-video", default=None)
    parser.add_argument(
        "--yolo-model", default=os.environ.get("MEMORYHPT_YOLO_WEIGHTS"),
        required=not bool(os.environ.get("MEMORYHPT_YOLO_WEIGHTS")),
    )
    parser.add_argument(
        "--sam2-checkpoint",
        default=os.environ.get("MEMORYHPT_SAM2_WEIGHTS"),
        required=not bool(os.environ.get("MEMORYHPT_SAM2_WEIGHTS")),
    )
    parser.add_argument(
        "--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml"
    )
    parser.add_argument("--sam2-image-size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--detector-device", default="cuda:0")
    parser.add_argument("--query-frequency", type=int, default=8)
    parser.add_argument("--detector-interval", type=int, default=5)
    parser.add_argument("--sam-interval", type=int, default=6)
    parser.add_argument("--sam-anchor-max-age-s", type=float, default=0.30)
    parser.add_argument("--flow-max-area-ratio", type=float, default=2.50)
    parser.add_argument("--flow-max-dimension-ratio", type=float, default=1.80)
    parser.add_argument("--detector-confidence", type=float, default=0.05)
    parser.add_argument("--detector-image-size", type=int, default=640)
    parser.add_argument("--acquisition-hits", type=int, default=3)
    parser.add_argument("--acquisition-margin", type=float, default=0.08)
    parser.add_argument("--acquisition-max-misses", type=int, default=1)
    parser.add_argument("--selection-geometry-weight", type=float, default=0.25)
    parser.add_argument("--selection-confidence-weight", type=float, default=0.75)
    parser.add_argument("--precommit-sam-iou", type=float, default=0.30)
    parser.add_argument("--precommit-sam-center-distance", type=float, default=0.12)
    parser.add_argument("--precommit-sam-timeout-s", type=float, default=0.50)
    parser.add_argument(
        "--gripper-self-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    return parser.parse_args()


def _latency_summary(values: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    for key, samples in sorted(values.items()):
        array = np.asarray(samples, dtype=np.float64)
        result[key] = {
            "count": int(len(array)),
            "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)),
            "max_ms": float(array.max()),
        }
    return result


def main() -> None:
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    output_path = Path(args.output_jsonl).expanduser().resolve()
    overlay_path = (
        None if args.overlay_video is None else Path(args.overlay_video).expanduser().resolve()
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    if args.start_frame < 0:
        raise ValueError("--start-frame must be non-negative")
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_frame))
    config = OnlineTrackerConfig(
        snapshot_path=output_path.with_suffix(".snapshot.json"),
        yolo_model=Path(args.yolo_model).expanduser(),
        sam2_checkpoint=Path(args.sam2_checkpoint).expanduser(),
        sam2_config=args.sam2_config,
        sam2_image_size=args.sam2_image_size,
        device=args.device,
        detector_device=args.detector_device,
        detector_image_size=args.detector_image_size,
        detector_confidence=args.detector_confidence,
        detector_interval_frames=args.detector_interval,
        sam_interval_frames=args.sam_interval,
        sam_anchor_max_age_s=args.sam_anchor_max_age_s,
        flow_max_area_ratio=args.flow_max_area_ratio,
        flow_max_dimension_ratio=args.flow_max_dimension_ratio,
        acquisition_hits=args.acquisition_hits,
        acquisition_margin=args.acquisition_margin,
        acquisition_max_misses=args.acquisition_max_misses,
        selection_geometry_weight=args.selection_geometry_weight,
        selection_confidence_weight=args.selection_confidence_weight,
        precommit_sam_iou=args.precommit_sam_iou,
        precommit_sam_center_distance=args.precommit_sam_center_distance,
        precommit_sam_timeout_s=args.precommit_sam_timeout_s,
        gripper_self_mask_enabled=args.gripper_self_mask,
        query_frequency=args.query_frequency,
    )
    detector = YoloWorldApricotDetector(config)
    sam = StreamingSam2Tiny(config)
    detector.warmup()
    sam.warmup()
    tracker = CausalApricotTracker(config, detector, sam)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if overlay_path is not None:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
    latencies: dict[str, list[float]] = defaultdict(list)
    states: dict[str, int] = defaultdict(int)
    start_ns = time.time_ns()
    processed_frames = 0
    frame_index = int(args.start_frame)
    with output_path.open("w", encoding="utf-8") as output:
        while args.max_frames is None or processed_frames < args.max_frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            phase = frame_index % max(1, args.query_frequency)
            packet = FramePacket(
                step=frame_index,
                timestamp_ns=start_ns + int(frame_index / fps * 1e9),
                image_rgb=frame_rgb,
                heavy_allowed=phase in set(config.gpu_slot_phases),
            )
            payload = tracker.process(packet)
            output.write(json.dumps(payload, separators=(",", ":")) + "\n")
            states[str(payload["tracker_state"])] += 1
            for key, value in payload.get("latency_ms", {}).items():
                latencies[key].append(float(value))
            if overlay_path is not None:
                visual = draw_target_tracker_overlay(
                    frame_rgb,
                    {**payload, "policy_condition_debug": {"valid": payload["target_valid"], "reason": "causal_replay"}},
                    now_s=packet.timestamp_ns / 1e9,
                )
                visual_bgr = cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)
                if writer is None:
                    height, width = visual_bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(overlay_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Unable to open overlay writer {overlay_path}")
                writer.write(visual_bgr)
            frame_index += 1
            processed_frames += 1
    capture.release()
    if writer is not None:
        writer.release()
    summary = {
        "video": str(video_path),
        "start_frame": int(args.start_frame),
        "frames": processed_frames,
        "fps": fps,
        "states": dict(states),
        "latency": _latency_summary(latencies),
        "output_jsonl": str(output_path),
        "overlay_video": None if overlay_path is None else str(overlay_path),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
