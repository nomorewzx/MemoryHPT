"""Roll out an optional-target History-8 HPT Base policy on PingTi.

This is intentionally a new entry point.  The established History-HPT rollout
is imported and reused without modifying its behavior.

The detector/tracker remains an independent asynchronous module and publishes
one atomic JSON snapshot. This script enforces target identity commitment, age
limits and the canonical ten-dimensional condition before passing it to HPT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import pingti_hpt_joint_receding_rollout as history_rollout
from egomimic.robot.online_apricot_target_tracker import (
    GPU_INFERENCE_LOCK,
    OnlineTrackerConfig,
    ProcessOnlineTargetProducer,
)
from egomimic.robot.so100_hpt_receding_rollout import SO100HPTPolicy
from egomimic.robot.target_condition_visualization import (
    AsyncTargetOverlayRecorder,
    read_atomic_json,
)


TARGET_RAW_KEY = "target_condition"
TARGET_DIM = 10


@dataclass(frozen=True)
class TargetSnapshot:
    capture_timestamp_s: float
    valid: bool
    bbox: np.ndarray
    velocity: np.ndarray
    track_id: str | None
    reset: bool = False
    source: str = "none"
    tracker_state: str = "UNKNOWN"


def _valid_bbox(bbox: np.ndarray) -> bool:
    return bool(
        bbox.shape == (4,)
        and np.all(np.isfinite(bbox))
        and 0.0 <= bbox[0] <= 1.0
        and 0.0 <= bbox[1] <= 1.0
        and 0.0 < bbox[2] <= 1.0
        and 0.0 < bbox[3] <= 1.0
    )


class OptionalTargetProvider:
    """Convert tracker snapshots into committed, fail-closed HPT conditions."""

    def __init__(
        self,
        snapshot_path: str | Path | None,
        *,
        max_age_s: float = 0.20,
        release_after_s: float = 0.50,
    ) -> None:
        if max_age_s <= 0 or release_after_s < max_age_s:
            raise ValueError("Require 0 < max_age_s <= release_after_s")
        self.snapshot_path = (
            None if snapshot_path is None else Path(snapshot_path).expanduser()
        )
        self.max_age_s = float(max_age_s)
        self.release_after_s = float(release_after_s)
        self.committed_track_id: str | None = None
        self.last_committed_time_s: float | None = None
        self.last_mtime_ns: int | None = None
        self.cached_snapshot: TargetSnapshot | None = None

    @staticmethod
    def no_target() -> np.ndarray:
        return np.zeros(TARGET_DIM, dtype=np.float32)

    @staticmethod
    def _parse(payload: dict[str, Any]) -> TargetSnapshot:
        bbox = np.asarray(
            payload.get("bbox_cxcywh", payload.get("bbox", [0, 0, 0, 0])),
            dtype=np.float32,
        )
        velocity = np.asarray(
            payload.get(
                "velocity_cxcywh_per_s",
                payload.get("velocity", [0, 0, 0, 0]),
            ),
            dtype=np.float32,
        )
        if bbox.shape != (4,) or velocity.shape != (4,):
            raise ValueError("bbox and velocity must contain four values")
        if payload.get("capture_timestamp_s") is not None:
            timestamp = float(payload["capture_timestamp_s"])
        elif payload.get("camera_timestamp_ns") is not None:
            timestamp = float(payload["camera_timestamp_ns"]) / 1e9
        else:
            raise KeyError("capture_timestamp_s or camera_timestamp_ns")
        track_id = payload.get("target_instance_id", payload.get("track_id"))
        if track_id in (None, -1, "-1"):
            track_id = None
        return TargetSnapshot(
            capture_timestamp_s=timestamp,
            valid=bool(payload.get("target_valid", payload.get("valid", False))),
            bbox=bbox,
            velocity=velocity,
            track_id=None if track_id is None else str(track_id),
            reset=bool(payload.get("reset", False)),
            source=str(payload.get("source", "none")),
            tracker_state=str(payload.get("tracker_state", "UNKNOWN")),
        )

    def _read_if_changed(self) -> TargetSnapshot | None:
        if self.snapshot_path is None or not self.snapshot_path.is_file():
            return self.cached_snapshot
        stat = self.snapshot_path.stat()
        if stat.st_mtime_ns == self.last_mtime_ns:
            return self.cached_snapshot
        # The producer must write to a temporary file and rename it over this
        # path. A single read therefore sees one complete JSON object.
        payload = json.loads(self.snapshot_path.read_text(encoding="utf-8"))
        self.cached_snapshot = self._parse(payload)
        self.last_mtime_ns = stat.st_mtime_ns
        return self.cached_snapshot

    def condition(self, now_s: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        now_s = time.time() if now_s is None else float(now_s)
        try:
            snapshot = self._read_if_changed()
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            return self.no_target(), {"valid": False, "reason": f"snapshot_error:{exc}"}
        if snapshot is None:
            return self.no_target(), {"valid": False, "reason": "no_snapshot"}
        age = max(0.0, now_s - snapshot.capture_timestamp_s)
        if snapshot.reset:
            self.committed_track_id = None
            self.last_committed_time_s = None
            return self.no_target(), {"valid": False, "reason": "explicit_reset", "age_s": age}

        candidate_ok = (
            snapshot.valid
            and snapshot.track_id is not None
            and _valid_bbox(snapshot.bbox)
            and np.all(np.isfinite(snapshot.velocity))
        )
        if (
            candidate_ok
            and age <= self.max_age_s
            and self.committed_track_id is None
        ):
            self.committed_track_id = snapshot.track_id
        identity_ok = candidate_ok and snapshot.track_id == self.committed_track_id

        fresh_identity = identity_ok and age <= self.max_age_s
        if fresh_identity:
            self.last_committed_time_s = now_s
        elif (
            self.last_committed_time_s is not None
            and now_s - self.last_committed_time_s > self.release_after_s
        ):
            self.committed_track_id = None
            self.last_committed_time_s = None

        current = fresh_identity
        if not current:
            reason = (
                "stale" if age > self.max_age_s else "identity_mismatch_or_invalid"
            )
            return self.no_target(), {
                "valid": False,
                "reason": reason,
                "age_s": age,
                "candidate_track_id": snapshot.track_id,
                "committed_track_id": self.committed_track_id,
            }

        condition = np.concatenate(
            (
                np.ones(1, dtype=np.float32),
                snapshot.bbox.astype(np.float32, copy=False),
                np.asarray([age], dtype=np.float32),
                snapshot.velocity.astype(np.float32, copy=False),
            )
        )
        return condition, {
            "valid": True,
            "reason": "committed",
            "age_s": age,
            "committed_track_id": self.committed_track_id,
            "source": snapshot.source,
            "tracker_state": snapshot.tracker_state,
        }


@dataclass(frozen=True)
class TargetVisualizationConfig:
    snapshot_path: Path | None
    overlay_video_path: Path | None
    metadata_jsonl_path: Path | None
    show_window: bool
    window_name: str = "Apricot target tracker"


_TARGET_VISUALIZATION_CONFIG: TargetVisualizationConfig | None = None
_ONLINE_TRACKER_CONFIG: OnlineTrackerConfig | None = None
_ONLINE_TRACKER_INSTANCE: ProcessOnlineTargetProducer | None = None
_LATEST_TARGET_DEBUG: dict[str, Any] = {
    "valid": False,
    "reason": "not_observed_yet",
}


class TargetOverlayDualVideoRecorder:
    """Record raw cameras plus a diagnostic wrist overlay on a separate stream."""

    def __init__(
        self,
        top_path: str | Path | None,
        wrist_path: str | Path | None,
        *,
        fps: float,
        codec: str,
        queue_size: int,
        every_n_steps: int,
    ) -> None:
        self.base = _ORIGINAL_DUAL_RECORDER(
            top_path,
            wrist_path,
            fps=fps,
            codec=codec,
            queue_size=queue_size,
            every_n_steps=every_n_steps,
        )
        config = _TARGET_VISUALIZATION_CONFIG
        if config is None:
            raise RuntimeError("Target visualization recorder was not configured")
        overlay_path = config.overlay_video_path
        if overlay_path is None and wrist_path is not None:
            raw_path = Path(wrist_path)
            overlay_path = raw_path.with_name(
                f"{raw_path.stem}_target_overlay{raw_path.suffix}"
            )
        metadata_path = config.metadata_jsonl_path
        if metadata_path is None and overlay_path is not None:
            metadata_path = overlay_path.with_suffix(".jsonl")
        self.config = TargetVisualizationConfig(
            snapshot_path=config.snapshot_path,
            overlay_video_path=overlay_path,
            metadata_jsonl_path=metadata_path,
            show_window=config.show_window,
            window_name=config.window_name,
        )
        self.overlay = AsyncTargetOverlayRecorder(
            overlay_path,
            metadata_path,
            fps=fps,
            codec=codec,
            queue_size=queue_size,
            every_n_steps=every_n_steps,
            show_window=config.show_window,
            window_name=config.window_name,
        )
        self.online_tracker: ProcessOnlineTargetProducer | None = None
        self._snapshot_payload: dict[str, Any] | None = None
        self._snapshot_mtime_ns: int | None = None
        self._snapshot_errors = 0

    def __enter__(self):
        global _ONLINE_TRACKER_INSTANCE
        base_started = False
        overlay_started = False
        try:
            # Start/pin the process first. Recorder threads created below then
            # inherit the policy-side CPU affinity and cannot consume the cores
            # reserved for the tracker process.
            if _ONLINE_TRACKER_CONFIG is not None:
                self.online_tracker = ProcessOnlineTargetProducer(
                    _ONLINE_TRACKER_CONFIG
                )
                self.online_tracker.start()
                _ONLINE_TRACKER_INSTANCE = self.online_tracker
            self.base.__enter__()
            base_started = True
            self.overlay.__enter__()
            overlay_started = True
        except Exception:
            if overlay_started:
                self.overlay.__exit__(None, None, None)
            if base_started:
                self.base.__exit__(None, None, None)
            if self.online_tracker is not None:
                self.online_tracker.close()
                self.online_tracker = None
                _ONLINE_TRACKER_INSTANCE = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ONLINE_TRACKER_INSTANCE
        if self.online_tracker is not None:
            self.online_tracker.close()
            _ONLINE_TRACKER_INSTANCE = None
        self.overlay.__exit__(exc_type, exc, tb)
        self.base.__exit__(exc_type, exc, tb)

    def enqueue(
        self,
        step: int,
        top_image: np.ndarray,
        wrist_image: np.ndarray | None,
    ) -> dict[str, bool]:
        result = self.base.enqueue(step, top_image, wrist_image)
        result["target_overlay"] = False
        result["target_tracker_frame"] = False
        if wrist_image is None:
            return result
        if self.online_tracker is not None:
            result["target_tracker_frame"] = self.online_tracker.submit(
                step, wrist_image, timestamp_ns=time.time_ns()
            )
        try:
            self._snapshot_payload, self._snapshot_mtime_ns = read_atomic_json(
                self.config.snapshot_path,
                previous_mtime_ns=self._snapshot_mtime_ns,
                previous_payload=self._snapshot_payload,
            )
        except (OSError, ValueError, json.JSONDecodeError):
            self._snapshot_errors += 1
        now_s = time.time()
        payload_for_visualization = (
            None
            if self._snapshot_payload is None
            else {
                **self._snapshot_payload,
                "policy_condition_debug": dict(_LATEST_TARGET_DEBUG),
            }
        )
        result["target_overlay"] = self.overlay.enqueue(
            step, wrist_image, payload_for_visualization, now_s=now_s
        )
        return result

    def summary(self) -> dict[str, Any]:
        return {
            **self.base.summary(),
            "target_overlay": self.overlay.summary(),
            "target_overlay_path": None
            if self.config.overlay_video_path is None
            else str(self.config.overlay_video_path),
            "target_metadata_jsonl": None
            if self.config.metadata_jsonl_path is None
            else str(self.config.metadata_jsonl_path),
            "snapshot_errors": int(self._snapshot_errors),
            "online_target_tracker": (
                None if self.online_tracker is None else self.online_tracker.summary()
            ),
        }


class TargetConditionedPolicy(SO100HPTPolicy):
    """Reject checkpoints that are not target-conditioned History-8 HPT Base."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        import torch

        self._torch = torch
        self._priority_stream = (
            torch.cuda.Stream(device=self.device, priority=-1)
            if self.device.type == "cuda"
            else None
        )
        blocks = len(self.policy_model.trunk["trunk"].blocks)
        if self.history_horizon != 8:
            raise ValueError(
                f"Target rollout requires History-8, checkpoint has {self.history_horizon}"
            )
        if int(self.policy_model.embed_dim) != 256 or blocks != 16:
            raise ValueError(
                "Target rollout requires HPT Base (embed_dim=256, blocks=16); "
                f"checkpoint has embed_dim={self.policy_model.embed_dim}, blocks={blocks}"
            )
        if TARGET_RAW_KEY not in self.expected_raw_proprio_keys.values():
            raise ValueError(
                f"Checkpoint does not contain optional {TARGET_RAW_KEY!r} input"
            )

    def _priority_call(self, function, *args, is_query: bool = False, **kwargs):
        tracker = _ONLINE_TRACKER_INSTANCE
        if is_query and tracker is not None:
            tracker.notify_policy_query_start()
        try:
            if self._priority_stream is None:
                return function(*args, **kwargs)
            with GPU_INFERENCE_LOCK:
                with self._torch.cuda.stream(self._priority_stream):
                    result = function(*args, **kwargs)
                self._priority_stream.synchronize()
            return result
        finally:
            if is_query and tracker is not None:
                tracker.notify_policy_query_end()

    def record_observation(self, *args, **kwargs):
        return self._priority_call(super().record_observation, *args, **kwargs)

    def predict_from_history(self, *args, **kwargs):
        return self._priority_call(
            super().predict_from_history, *args, is_query=True, **kwargs
        )

    def predict(self, *args, **kwargs):
        return self._priority_call(super().predict, *args, is_query=True, **kwargs)


class TargetConditionedLiveSource(history_rollout.LivePingtiSource):
    def __init__(self, args: argparse.Namespace):
        super().__init__(args)
        self.target_provider = OptionalTargetProvider(
            args.target_snapshot,
            max_age_s=args.target_max_age_s,
            release_after_s=args.target_release_after_s,
        )

    def observe(self) -> dict[str, Any]:
        observation = super().observe()
        if _ONLINE_TRACKER_INSTANCE is not None:
            joint_position = history_rollout.current_joint_pos_from_observation(
                observation
            )
            _ONLINE_TRACKER_INSTANCE.notify_gripper(float(joint_position[-1]))
        condition, debug = self.target_provider.condition()
        global _LATEST_TARGET_DEBUG
        _LATEST_TARGET_DEBUG = dict(debug)
        observation[TARGET_RAW_KEY] = condition
        observation["target_condition_debug"] = debug
        return observation


def target_extra_raw_states(
    policy: SO100HPTPolicy, observation: dict[str, Any]
) -> dict[str, np.ndarray]:
    extra = _ORIGINAL_EXTRA_STATES(policy, observation)
    if policy.expects_raw_state_key(TARGET_RAW_KEY):
        value = np.asarray(observation.get(TARGET_RAW_KEY), dtype=np.float32)
        if value.shape != (TARGET_DIM,):
            raise ValueError(
                f"Expected live {TARGET_RAW_KEY} shape {(TARGET_DIM,)}, got {value.shape}"
            )
        extra[TARGET_RAW_KEY] = value
    return extra


def _parse_target_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--target-snapshot",
        default=None,
        help=(
            "Atomic JSON snapshot published by the independent YOLO/SAM2/flow "
            "tracker. Omit to force optional target-off mode."
        ),
    )
    parser.add_argument("--target-max-age-s", type=float, default=0.20)
    parser.add_argument("--target-release-after-s", type=float, default=0.50)
    parser.add_argument(
        "--target-viz-overlay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Record a separate annotated wrist stream when video recording is "
            "enabled (default: true). Use --no-target-viz-overlay to disable."
        ),
    )
    parser.add_argument(
        "--target-viz-video-path",
        default=None,
        help=(
            "Annotated wrist video path. By default, derive *_target_overlay "
            "from --wrist-video-path."
        ),
    )
    parser.add_argument(
        "--target-viz-jsonl",
        default=None,
        help="Per-frame tracker metadata JSONL; defaults beside overlay video.",
    )
    parser.add_argument(
        "--target-viz-window",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the annotated wrist stream in a local OpenCV window.",
    )
    parser.add_argument(
        "--online-target-tracker",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run causal YOLO-World + SAM2 Tiny + optical flow on wrist frames.",
    )
    parser.add_argument(
        "--target-yolo-model",
        default=os.environ.get("MEMORYHPT_YOLO_WEIGHTS"),
        help="Detector checkpoint; required for online tracking (or set MEMORYHPT_YOLO_WEIGHTS).",
    )
    parser.add_argument(
        "--target-sam2-checkpoint",
        default=os.environ.get("MEMORYHPT_SAM2_WEIGHTS"),
        help="SAM2 checkpoint; required for online tracking (or set MEMORYHPT_SAM2_WEIGHTS).",
    )
    parser.add_argument(
        "--target-sam2-config",
        default="configs/sam2.1/sam2.1_hiera_t.yaml",
    )
    parser.add_argument("--target-sam2-image-size", type=int, default=512)
    parser.add_argument(
        "--target-tracker-device",
        default="cuda:0",
        help=(
            "SAM2 device (default: cuda:0). The tracker runs in an isolated "
            "process and schedules GPU work immediately after HPT queries."
        ),
    )
    parser.add_argument(
        "--target-detector-device",
        default="cuda:0",
        help="YOLO device (default: cuda:0; causally scheduled with SAM2).",
    )
    parser.add_argument("--target-detector-image-size", type=int, default=640)
    parser.add_argument("--target-detector-confidence", type=float, default=0.05)
    parser.add_argument("--target-detector-interval", type=int, default=5)
    parser.add_argument(
        "--target-sam-interval",
        type=int,
        default=6,
        help="Run SAM2 every N wrist frames (default: 6, about 5 Hz at 30 FPS).",
    )
    parser.add_argument(
        "--target-sam-anchor-max-age-s",
        type=float,
        default=0.30,
        help="Fail target-off when no authoritative YOLO/SAM anchor is this fresh.",
    )
    parser.add_argument(
        "--target-flow-max-area-ratio",
        type=float,
        default=2.50,
        help="Reject a query-only flow projection beyond this anchor area ratio.",
    )
    parser.add_argument(
        "--target-flow-max-dimension-ratio",
        type=float,
        default=1.80,
        help="Reject per-axis flow scale outside [1/r, r] from the anchor.",
    )
    parser.add_argument("--target-acquisition-hits", type=int, default=3)
    parser.add_argument("--target-acquisition-margin", type=float, default=0.08)
    parser.add_argument("--target-acquisition-max-misses", type=int, default=1)
    parser.add_argument(
        "--target-selection-geometry-weight",
        type=float,
        default=0.25,
        help="Weight of the fixed gripper-point prior during pre-commit selection.",
    )
    parser.add_argument(
        "--target-selection-confidence-weight", type=float, default=0.75
    )
    parser.add_argument("--target-precommit-sam-iou", type=float, default=0.30)
    parser.add_argument(
        "--target-precommit-sam-center-distance", type=float, default=0.12
    )
    parser.add_argument(
        "--target-precommit-sam-min-area-ratio", type=float, default=0.40
    )
    parser.add_argument(
        "--target-precommit-sam-max-area-ratio", type=float, default=2.50
    )
    parser.add_argument("--target-precommit-sam-timeout-s", type=float, default=0.50)
    parser.add_argument("--target-lost-grace-s", type=float, default=0.35)
    parser.add_argument("--target-gripper-close-threshold", type=float, default=20.0)
    parser.add_argument("--target-gripper-open-threshold", type=float, default=28.0)
    parser.add_argument(
        "--target-gripper-self-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reject detector/tracker regions dominated by the wrist gripper.",
    )
    parser.add_argument(
        "--target-gripper-candidate-overlap", type=float, default=0.45
    )
    parser.add_argument("--target-gripper-track-overlap", type=float, default=0.55)
    args, remaining = parser.parse_known_args(argv)
    if args.online_target_tracker and not any(flag in argv for flag in ("--help", "-h")):
        for flag, value in (
            ("--target-yolo-model", args.target_yolo_model),
            ("--target-sam2-checkpoint", args.target_sam2_checkpoint),
        ):
            if not value or not Path(value).expanduser().is_file():
                parser.error(f"{flag} must point to an existing checkpoint for online tracking")
    return args, remaining


_ORIGINAL_EXTRA_STATES = history_rollout.policy_extra_raw_states_from_observation
_ORIGINAL_DUAL_RECORDER = history_rollout.AsyncDualVideoRecorder


def main() -> None:
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(
            "Target-condition options:\n"
            "  --target-snapshot PATH          atomic tracker JSON; omit for target-off\n"
            "  --target-max-age-s SECONDS      maximum usable bbox age (default: 0.20)\n"
            "  --target-release-after-s SEC    release stale committed ID (default: 0.50)\n"
            "  --[no-]target-viz-overlay       separate annotated wrist recording\n"
            "  --target-viz-video-path PATH    annotated wrist video output\n"
            "  --target-viz-jsonl PATH         per-frame tracker metadata output\n"
            "  --target-viz-window             display annotated wrist view live\n"
            "  --online-target-tracker         causal YOLO + SAM2 Tiny + flow producer\n"
            "  --target-yolo-model PATH        YOLO-World checkpoint\n"
            "  --target-sam2-checkpoint PATH   SAM2.1 Hiera Tiny checkpoint\n"
            "  --target-tracker-device DEVICE  SAM2 device (default: cuda:0)\n"
            "  --target-detector-device DEVICE YOLO device (default: cuda:0)\n"
            "  --target-sam-interval N         SAM2 cadence (default: 6 frames)\n"
            "  --target-sam-anchor-max-age-s S fail target-off on a stale anchor\n"
            "  --target-selection-geometry-weight W fixed gripper prior (default: 0.25)\n"
            "  --target-selection-confidence-weight W detector confidence (default: 0.75)\n"
            "  --target-precommit-sam-iou X    minimum YOLO/SAM2 agreement (default: 0.30)\n"
        )
    target_args, remaining = _parse_target_args(sys.argv[1:])
    if not any(
        item == "--action-representation"
        or item.startswith("--action-representation=")
        for item in remaining
    ):
        remaining.extend(["--action-representation", "joint_query_delta"])
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        args = history_rollout.parse_args()
    finally:
        sys.argv = original_argv
    for key, value in vars(target_args).items():
        setattr(args, key, value)

    if args.online_target_tracker and args.target_snapshot is None:
        args.target_snapshot = "/tmp/egoverse_apricot_target_snapshot.json"

    global _TARGET_VISUALIZATION_CONFIG
    _TARGET_VISUALIZATION_CONFIG = TargetVisualizationConfig(
        snapshot_path=(
            None
            if args.target_snapshot is None
            else Path(args.target_snapshot).expanduser()
        ),
        overlay_video_path=(
            None
            if args.target_viz_video_path is None
            else Path(args.target_viz_video_path).expanduser()
        ),
        metadata_jsonl_path=(
            None
            if args.target_viz_jsonl is None
            else Path(args.target_viz_jsonl).expanduser()
        ),
        show_window=bool(args.target_viz_window),
    )

    global _ONLINE_TRACKER_CONFIG
    if args.online_target_tracker:
        if args.query_frequency < 4:
            raise ValueError(
                "Online GPU tracker requires --query-frequency >= 4 so heavy "
                "work can run after a policy query without overlapping the next query"
            )
        _ONLINE_TRACKER_CONFIG = OnlineTrackerConfig(
            snapshot_path=Path(args.target_snapshot).expanduser(),
            yolo_model=Path(args.target_yolo_model).expanduser(),
            sam2_checkpoint=Path(args.target_sam2_checkpoint).expanduser(),
            sam2_config=str(args.target_sam2_config),
            sam2_image_size=int(args.target_sam2_image_size),
            device=str(args.target_tracker_device),
            detector_device=str(args.target_detector_device),
            detector_image_size=int(args.target_detector_image_size),
            detector_confidence=float(args.target_detector_confidence),
            detector_interval_frames=int(args.target_detector_interval),
            sam_interval_frames=int(args.target_sam_interval),
            sam_anchor_max_age_s=float(args.target_sam_anchor_max_age_s),
            flow_max_area_ratio=float(args.target_flow_max_area_ratio),
            flow_max_dimension_ratio=float(args.target_flow_max_dimension_ratio),
            acquisition_hits=int(args.target_acquisition_hits),
            acquisition_margin=float(args.target_acquisition_margin),
            acquisition_max_misses=int(args.target_acquisition_max_misses),
            selection_geometry_weight=float(args.target_selection_geometry_weight),
            selection_confidence_weight=float(args.target_selection_confidence_weight),
            precommit_sam_iou=float(args.target_precommit_sam_iou),
            precommit_sam_center_distance=float(
                args.target_precommit_sam_center_distance
            ),
            precommit_sam_min_area_ratio=float(
                args.target_precommit_sam_min_area_ratio
            ),
            precommit_sam_max_area_ratio=float(
                args.target_precommit_sam_max_area_ratio
            ),
            precommit_sam_timeout_s=float(args.target_precommit_sam_timeout_s),
            lost_grace_s=float(args.target_lost_grace_s),
            gripper_close_threshold=float(args.target_gripper_close_threshold),
            gripper_open_threshold=float(args.target_gripper_open_threshold),
            gripper_self_mask_enabled=bool(args.target_gripper_self_mask),
            gripper_candidate_overlap=float(args.target_gripper_candidate_overlap),
            gripper_track_overlap=float(args.target_gripper_track_overlap),
            query_frequency=int(args.query_frequency),
            # Phase 0 is the HPT query. Leave the final phase empty as a guard
            # band, and let detector/SAM honor their own intervals everywhere
            # else between two queries. This also works for q=25 deployments.
            gpu_slot_phases=tuple(range(1, int(args.query_frequency) - 1)),
        )
    else:
        _ONLINE_TRACKER_CONFIG = None

    # Patch only this process. The original History-HPT rollout file and its
    # default behavior remain untouched.
    history_rollout.SO100HPTPolicy = TargetConditionedPolicy
    history_rollout.LivePingtiSource = TargetConditionedLiveSource
    history_rollout.policy_extra_raw_states_from_observation = target_extra_raw_states
    visualization_requested = bool(
        args.online_target_tracker
        or args.target_viz_window
        or (
            args.target_viz_overlay
            and (
                args.record_video
                or args.target_viz_video_path is not None
                or args.target_viz_jsonl is not None
            )
        )
    )
    if visualization_requested:
        history_rollout.AsyncDualVideoRecorder = TargetOverlayDualVideoRecorder
    history_rollout.run(args)


if __name__ == "__main__":
    main()
