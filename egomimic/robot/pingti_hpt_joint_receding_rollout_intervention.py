"""Shared rollout engine for the dedicated Gamepad and SO101 entry points.

The ordinary HPT rollout intentionally does not import this module.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from egomimic.robot.joint_gamepad import (
    DEFAULT_TELEOP_GRIPPER_SPEED,
    DEFAULT_TELEOP_JOINT_SPEED,
    ControlMode,
    FreezeAndCorrectController,
    GamepadMapper,
    GamepadMapping,
    GamepadMappingError,
    JointGamepadCommand,
    PygameGamepad,
    RawGamepadState,
)
from egomimic.robot.robot_utils import RateLoop
from egomimic.robot.so101_dagger import (
    DEFAULT_ALIGNMENT_SPEED,
    DEFAULT_ALIGNMENT_TOLERANCE,
    AtomicDaggerEpisodeRecorder,
    SO101DaggerController,
    SO101DaggerDecision,
    SO101DaggerMode,
    SO101OperatorCommand,
    SO101TemporaryLeader,
    TerminalKeyboard,
)
from egomimic.robot.so100_hpt_receding_rollout import (
    ACTION_REPRESENTATION_JOINT,
    ACTION_REPRESENTATION_JOINT_QUERY_DELTA,
    AsyncVideoRecorder,
    JsonlLogger,
    SO100HPTPolicy,
    blend_replanned_chunk,
    current_joint_pos_from_observation,
    numeric_sequence_stats,
    resample_action_chunk,
    step_record_base,
    timed,
)

PINGTI_ARM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
GRIPPER_NAME = "gripper"
DEFAULT_ROBOT_TYPE = "pingti_lite_follower"
DEFAULT_ROBOT_ID = "bimanual_pingti_follower_right"
DEFAULT_PORT = "/dev/ttyUSB0"
DEFAULT_TOP_CAMERA = "4"
DEFAULT_WRIST_CAMERA = "6"
DEFAULT_TOP_CAMERA_KEY = "observation.images.top"
DEFAULT_WRIST_CAMERA_KEY = "observation.images.right"
DEFAULT_QUERY_FREQUENCY = 5
DEFAULT_RESAMPLED_ACTION_LEN = 30
JOINT_LOAD_RAW_KEY = "observations.state.joint_load"
DEFAULT_GAMEPAD_CONFIG = (
    Path(__file__).resolve().parent
    / "gamepad_configs"
    / "8bitdo_ultimate_2c_xinput.json"
)


@dataclass
class JointSafety:
    max_joint_delta: float
    max_gripper_delta: float
    gripper_min: float
    gripper_max: float
    joint_min: np.ndarray | None
    joint_max: np.ndarray | None
    joint_limit_margin: float

    def clip(self, current: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        current = np.asarray(current, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if current.shape != (6,) or target.shape != (6,):
            raise ValueError(
                f"Expected current/target joint shape (6,), got {current.shape} and {target.shape}"
            )

        raw_delta = target - current
        delta = raw_delta.copy()
        delta[:5] = np.clip(delta[:5], -self.max_joint_delta, self.max_joint_delta)
        delta[5] = np.clip(delta[5], -self.max_gripper_delta, self.max_gripper_delta)
        safe = current + delta
        before_gripper_range = float(safe[5])
        safe[5] = np.clip(safe[5], self.gripper_min, self.gripper_max)

        joint_range_clipped = False
        if self.joint_min is not None and self.joint_max is not None:
            lo = self.joint_min + self.joint_limit_margin
            hi = self.joint_max - self.joint_limit_margin
            before = safe[:5].copy()
            safe[:5] = np.clip(safe[:5], lo, hi)
            joint_range_clipped = bool(np.any(np.abs(safe[:5] - before) > 1e-6))

        debug = {
            "raw_target": target.tolist(),
            "safe_target": safe.tolist(),
            "raw_delta": raw_delta.tolist(),
            "safe_delta": (safe - current).tolist(),
            "max_joint_delta": float(self.max_joint_delta),
            "max_gripper_delta": float(self.max_gripper_delta),
            "joint_delta_limited": bool(np.any(np.abs(delta[:5] - raw_delta[:5]) > 1e-6)),
            "gripper_delta_limited": bool(abs(delta[5] - raw_delta[5]) > 1e-6),
            "gripper_range_clipped": bool(abs(safe[5] - before_gripper_range) > 1e-6),
            "joint_range_clipped": joint_range_clipped,
        }
        return safe.astype(np.float64), debug


class AsyncDualVideoRecorder:
    def __init__(
        self,
        top_path: str | Path | None,
        wrist_path: str | Path | None,
        *,
        fps: float,
        codec: str,
        queue_size: int,
        every_n_steps: int,
    ):
        self.top = AsyncVideoRecorder(
            top_path,
            fps=fps,
            codec=codec,
            queue_size=queue_size,
            every_n_steps=every_n_steps,
            input_color="rgb",
        )
        self.wrist = AsyncVideoRecorder(
            wrist_path,
            fps=fps,
            codec=codec,
            queue_size=queue_size,
            every_n_steps=every_n_steps,
            input_color="rgb",
        )

    def __enter__(self):
        self.top.__enter__()
        self.wrist.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.top.__exit__(exc_type, exc, tb)
        self.wrist.__exit__(exc_type, exc, tb)

    def enqueue(self, step: int, top_image: np.ndarray, wrist_image: np.ndarray | None) -> dict[str, bool]:
        return {
            "top": self.top.enqueue(step, top_image),
            "wrist": False if wrist_image is None else self.wrist.enqueue(step, wrist_image),
        }

    def summary(self) -> dict[str, Any]:
        return {"top": self.top.summary(), "wrist": self.wrist.summary()}


class LivePingtiSource:
    def __init__(self, args: argparse.Namespace):
        from lerobot.cameras import ColorMode, Cv2Rotation
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        from pingti.robots.pingti_follower.config_pingti_follower import (
            PingtiFollowerConfig,
            PingtiLiteFollowerConfig,
        )
        from pingti.robots.pingti_follower.pingti_follower import (
            PingtiFollower,
            PingtiLiteFollower,
        )

        top_camera = OpenCVCameraConfig(
            index_or_path=self._camera_index_or_path(args.top_camera),
            fps=args.camera_fps,
            width=args.camera_width,
            height=args.camera_height,
            color_mode=ColorMode.RGB,
            rotation=Cv2Rotation.ROTATE_180 if args.top_rotate_180 else Cv2Rotation.NO_ROTATION,
            fourcc=args.camera_fourcc,
        )
        wrist_camera = OpenCVCameraConfig(
            index_or_path=self._camera_index_or_path(args.wrist_camera),
            fps=args.camera_fps,
            width=args.camera_width,
            height=args.camera_height,
            color_mode=ColorMode.RGB,
            rotation=Cv2Rotation.ROTATE_180 if args.wrist_rotate_180 else Cv2Rotation.NO_ROTATION,
            fourcc=args.camera_fourcc,
        )
        cameras = {
            args.top_camera_key: top_camera,
            args.wrist_camera_key: wrist_camera,
        }
        if args.robot_type == "pingti_lite_follower":
            config_cls = PingtiLiteFollowerConfig
            robot_cls = PingtiLiteFollower
        elif args.robot_type == "pingti_follower":
            config_cls = PingtiFollowerConfig
            robot_cls = PingtiFollower
        else:
            raise ValueError(f"Unsupported --robot-type {args.robot_type!r}")

        cfg = config_cls(
            port=args.port,
            id=args.robot_id,
            cameras=cameras,
            use_degrees=bool(args.use_degrees),
            disable_torque_on_disconnect=not args.keep_torque_on_disconnect,
            max_relative_target=args.lerobot_max_relative_target,
            calibration_dir=Path(args.calibration_dir).expanduser() if args.calibration_dir else None,
            use_force_proxy=bool(args.use_force_proxy),
            action_filter_type=args.action_filter_type,
            action_filter_alpha=args.action_filter_alpha,
            action_filter_window_size=args.action_filter_window_size,
            action_filter_adaptation_threshold=args.action_filter_adaptation_threshold,
        )
        self.robot = robot_cls(cfg)
        self.top_camera_key = args.top_camera_key
        self.wrist_camera_key = args.wrist_camera_key

    @staticmethod
    def _camera_index_or_path(value: str) -> int | Path:
        return int(value) if str(value).isdigit() else Path(value).expanduser()

    def connect(self, calibrate: bool) -> None:
        if not calibrate:
            expected = set(self.robot.bus.motors)
            loaded = set(self.robot.calibration)
            missing = sorted(expected - loaded)
            if missing:
                raise RuntimeError(
                    "No complete PingTi calibration was loaded before connecting. "
                    f"Expected file: {self.robot.calibration_fpath}. "
                    f"Missing motor entries: {missing}. "
                    "Select the existing calibration with --robot-id/--calibration-dir, "
                    "or pass --calibrate only if you intend to run interactive calibration."
                )
        self.robot.connect(calibrate=calibrate)

    def disconnect(self) -> None:
        self.robot.disconnect()

    def observe(self) -> dict[str, Any]:
        obs = self.robot.get_observation()
        missing = [key for key in [self.top_camera_key, self.wrist_camera_key] if key not in obs]
        if missing:
            raise KeyError(f"Missing camera keys {missing}; observation keys={list(obs)}")
        q = np.asarray([float(obs[f"{name}.pos"]) for name in PINGTI_ARM_JOINT_NAMES], dtype=np.float64)
        gripper = float(obs[f"{GRIPPER_NAME}.pos"])
        load = None
        if self.robot.config.use_force_proxy:
            load_names = [*PINGTI_ARM_JOINT_NAMES, GRIPPER_NAME]
            load_keys = [f"{name}.present_load" for name in load_names]
            missing_load = [key for key in load_keys if key not in obs]
            if missing_load:
                raise KeyError(
                    f"Missing present_load keys {missing_load}; observation keys={list(obs)}"
                )
            load = np.asarray([float(obs[key]) for key in load_keys], dtype=np.float64)
        return {
            "image": np.asarray(obs[self.top_camera_key]),
            "wrist_image": np.asarray(obs[self.wrist_camera_key]),
            "q": q,
            "gripper": gripper,
            "load": load,
            "raw": obs,
        }

    def send(self, joint_pos: np.ndarray) -> dict[str, Any]:
        joint_pos = np.asarray(joint_pos, dtype=np.float64)
        if joint_pos.shape != (6,):
            raise ValueError(f"Expected joint_pos shape (6,), got {joint_pos.shape}")
        action = {f"{name}.pos": float(joint_pos[i]) for i, name in enumerate(PINGTI_ARM_JOINT_NAMES)}
        action[f"{GRIPPER_NAME}.pos"] = float(joint_pos[5])
        return self.robot.send_action(action)


def build_log_path(args: argparse.Namespace) -> Path | None:
    if args.log_jsonl is not None:
        return Path(args.log_jsonl).expanduser()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("logs/pingti_hpt/rollout_logs") / f"pingti_hpt_joint_rollout_{stamp}.jsonl"


def build_video_paths(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    if not args.record_video:
        return None, None
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if args.video_path is not None:
        top_path = Path(args.video_path).expanduser()
    else:
        top_path = Path("logs/pingti_hpt/rollout_videos") / f"pingti_hpt_joint_top_{stamp}.mp4"
    if args.wrist_video_path is not None:
        wrist_path = Path(args.wrist_video_path).expanduser()
    else:
        wrist_path = top_path.with_name(top_path.stem + "_wrist" + top_path.suffix)
    return top_path, wrist_path


def build_dagger_zarr_path(args: argparse.Namespace) -> Path | None:
    if not args.so101_dagger or not args.record_dagger_zarr:
        return None
    if args.dagger_zarr_path is not None:
        path = Path(args.dagger_zarr_path).expanduser()
        if path.suffix != ".zarr":
            raise ValueError("--dagger-zarr-path must end in .zarr")
        return path
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path(args.dagger_zarr_root).expanduser() / (
        f"pingti_so101_dagger_{stamp}.zarr"
    )


def rollout_start_record(
    args: argparse.Namespace,
    *,
    dry_run: bool,
    log_path: Path | None,
    top_video_path: Path | None,
    wrist_video_path: Path | None,
    policy: SO100HPTPolicy,
) -> dict[str, Any]:
    record = step_record_base(-1, dry_run)
    record.update(
        {
            "event": "rollout_start",
            "argv": list(sys.argv),
            "checkpoint": str(Path(args.checkpoint).expanduser()),
            "robot": args.robot_type,
            "robot_id": args.robot_id,
            "port": args.port,
            "use_degrees": bool(args.use_degrees),
            "keep_torque_on_disconnect": bool(args.keep_torque_on_disconnect),
            "use_force_proxy": bool(args.use_force_proxy),
            "top_camera": args.top_camera,
            "wrist_camera": args.wrist_camera,
            "top_camera_key": args.top_camera_key,
            "wrist_camera_key": args.wrist_camera_key,
            "top_rotate_180": bool(args.top_rotate_180),
            "wrist_rotate_180": bool(args.wrist_rotate_180),
            "frequency": float(args.frequency),
            "query_frequency": int(args.query_frequency),
            "resampled_action_len": int(args.resampled_action_len),
            "action_start_index": int(args.action_start_index),
            "action_stride": int(args.action_stride),
            "rollout_blend_steps": int(args.rollout_blend_steps),
            "max_steps": int(args.max_steps),
            "max_joint_delta": float(args.max_joint_delta),
            "max_gripper_delta": float(args.max_gripper_delta),
            "gripper_min": float(args.gripper_min),
            "gripper_max": float(args.gripper_max),
            "lerobot_max_relative_target": args.lerobot_max_relative_target,
            "stuck_action": args.stuck_action,
            "stuck_window": int(args.stuck_window),
            "stuck_command_threshold": float(
                args.stuck_command_threshold_deg
            ),
            "stuck_motion_threshold": float(
                args.stuck_motion_threshold_deg
            ),
            "log_jsonl": None if log_path is None else str(log_path),
            "top_video_path": None if top_video_path is None else str(top_video_path),
            "wrist_video_path": None if wrist_video_path is None else str(wrist_video_path),
            "action_representation": args.action_representation,
            "action_key": policy.prediction_key,
            "raw_state_key": policy.raw_state_key,
            "raw_action_key": policy.raw_action_key,
            "policy_head_class": policy.head.__class__.__name__,
            "policy_head_action_horizon": (
                None if policy.head_action_horizon is None else int(policy.head_action_horizon)
            ),
            "policy_rollout_action_horizon": int(policy.action_horizon),
            "policy_num_inference_steps": (
                None if policy.num_inference_steps is None else int(policy.num_inference_steps)
            ),
            "policy_expected_camera_keys": list(policy.expected_camera_keys),
            "policy_expected_raw_camera_keys": dict(policy.expected_raw_camera_keys),
            "policy_requires_wrist_image": bool(policy.requires_wrist_image),
            "policy_expected_proprio_keys": list(policy.expected_proprio_keys),
            "policy_extra_raw_state_keys": list(policy.extra_raw_state_keys),
            "policy_uses_temporal_history": bool(policy.uses_temporal_history),
            "policy_history_horizon": int(policy.history_horizon),
            "policy_history_stride": int(policy.history_stride),
            "policy_history_buffer_horizon": int(
                policy.history_buffer_horizon
            ),
            "policy_history_actions_enabled": bool(
                policy.history_actions_enabled
            ),
            "policy_history_encoder": policy.history_encoder_name,
            "gamepad": {
                "enabled": bool(args.gamepad),
                "role": "joint_velocity" if args.gamepad else None,
                "config": None if not args.gamepad else str(Path(args.gamepad_config).expanduser()),
                "device_index": int(args.gamepad_device_index),
                "name_contains": args.gamepad_name_contains,
                "description": getattr(args, "gamepad_description", None),
                "start_mode": args.gamepad_start_mode,
                "joint_speed": (
                    [float(value) for value in args.gamepad_joint_speed]
                    if args.gamepad
                    else None
                ),
                "gripper_speed": (
                    float(args.gamepad_gripper_speed) if args.gamepad else None
                ),
            },
            "keyboard": {
                "enabled": bool(args.so101_dagger),
                "align": "T or Space",
                "confirm_takeover": "Enter after READY",
                "hold": "H",
                "policy": "P",
                "abort": "Q",
            },
            "so101_dagger": {
                "enabled": bool(args.so101_dagger),
                "port": args.so101_port,
                "robot_id": args.so101_robot_id,
                "calibration_file": args.so101_calibration_file,
                "keep_torque_on_disconnect": bool(
                    args.so101_keep_torque_on_disconnect
                ),
                "alignment_speed": [float(value) for value in args.so101_align_speed],
                "alignment_tolerance": [
                    float(value) for value in args.so101_align_tolerance
                ],
                "alignment_stable_steps": int(args.so101_align_stable_steps),
                "alignment_timeout_s": float(args.so101_align_timeout_s),
                "align_only": bool(args.so101_align_only),
                "delta_scale": [float(value) for value in args.so101_delta_scale],
                "limit_margin": float(args.so101_limit_margin),
                "zarr_path": args.dagger_zarr_path,
            },
        }
    )
    return record


def joint_load_from_observation(obs: dict[str, Any]) -> np.ndarray | None:
    load = obs.get("load")
    if load is None:
        return None
    load = np.asarray(load, dtype=np.float64)
    if load.shape != (6,):
        raise ValueError(f"Expected load shape (6,), got {load.shape}")
    return load


def policy_extra_raw_states_from_observation(
    policy: SO100HPTPolicy,
    obs: dict[str, Any],
) -> dict[str, np.ndarray]:
    if not policy.expects_raw_state_key(JOINT_LOAD_RAW_KEY):
        return {}
    load = joint_load_from_observation(obs)
    if load is None:
        raise KeyError(
            f"Checkpoint expects {JOINT_LOAD_RAW_KEY}, but live observation did not include load. "
            "Enable PingTi force proxy / Present_Load collection."
        )
    return {JOINT_LOAD_RAW_KEY: load}


def sent_joint_action(
    sent: dict[str, Any],
    fallback: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Recover the command accepted by the robot API for causal history."""
    fallback = np.asarray(fallback, dtype=np.float64)
    action_keys = [
        *[f"{name}.pos" for name in PINGTI_ARM_JOINT_NAMES],
        f"{GRIPPER_NAME}.pos",
    ]
    if isinstance(sent, dict) and all(key in sent for key in action_keys):
        return (
            np.asarray([float(sent[key]) for key in action_keys], dtype=np.float64),
            "robot_send_result",
        )
    return fallback.copy(), "safe_target_fallback"


def disconnected_gamepad_command(state: RawGamepadState) -> JointGamepadCommand:
    """Create the fail-safe input consumed after a mapping or device error."""
    disconnected = RawGamepadState(
        axes=state.axes,
        buttons=state.buttons,
        connected=False,
        timestamp=state.timestamp,
        name=state.name,
    )
    return JointGamepadCommand(
        joint_velocity=np.zeros(5, dtype=np.float64),
        gripper_velocity=0.0,
        deadman=False,
        resume=False,
        abort=False,
        speed_scale=0.0,
        connected=False,
        raw_state=disconnected,
    )


def poll_mapped_gamepad(
    device: PygameGamepad,
    mapper: GamepadMapper,
) -> tuple[JointGamepadCommand, str | None]:
    state = device.poll()
    try:
        return mapper.map(state), None
    except GamepadMappingError as exc:
        return disconnected_gamepad_command(state), str(exc)


def gamepad_step_record(
    command: JointGamepadCommand,
    *,
    mode: ControlMode,
    events: list[str],
    mapping_error: str | None,
    queue_invalidated: bool,
) -> dict[str, Any]:
    raw = command.raw_state
    return {
        "control_mode": mode.value,
        "intervention_mask": mode == ControlMode.TAKEOVER,
        "gamepad_events": list(events),
        "gamepad_connected": bool(command.connected),
        "gamepad_mapping_error": mapping_error,
        "gamepad_deadman": bool(command.deadman),
        "gamepad_resume": bool(command.resume),
        "gamepad_abort": bool(command.abort),
        "gamepad_speed_scale": float(command.speed_scale),
        "gamepad_joint_velocity": command.joint_velocity.tolist(),
        "gamepad_gripper_velocity": float(command.gripper_velocity),
        "gamepad_raw_axes": list(raw.axes),
        "gamepad_pressed_buttons": [
            index for index, pressed in enumerate(raw.buttons) if pressed
        ],
        "policy_queue_invalidated": bool(queue_invalidated),
    }


def so101_dagger_step_record(
    command: SO101OperatorCommand,
    decision: SO101DaggerDecision,
    *,
    so101_joint_pos: np.ndarray,
    events: list[str],
    input_error: str | None,
    queue_invalidated: bool,
    so101_command_result: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "control_mode": decision.mode.value,
        "intervention_mask": decision.mode is SO101DaggerMode.TAKEOVER,
        "expert_action_available": decision.mode is SO101DaggerMode.TAKEOVER,
        "so101_dagger_events": list(events),
        "so101_dagger_input_error": input_error,
        "keyboard_connected": bool(command.connected),
        "keyboard_takeover_latched": bool(command.takeover),
        "keyboard_confirm_takeover": bool(command.confirm_takeover),
        "keyboard_hold": bool(command.hold),
        "keyboard_resume": bool(command.resume),
        "keyboard_abort": bool(command.abort),
        "keyboard_events": list(command.key_events),
        "policy_queue_invalidated": bool(queue_invalidated),
        "so101_joint_pos": np.asarray(so101_joint_pos, dtype=np.float64).tolist(),
        "so101_target_joint_pos": decision.so101_target.tolist(),
        "so101_torque_enabled": bool(decision.so101_torque_enabled),
        "so101_command_result": so101_command_result,
        "so101_alignment_goal": (
            None if decision.alignment_goal is None else decision.alignment_goal.tolist()
        ),
        "so101_alignment_error": (
            None if decision.alignment_error is None else decision.alignment_error.tolist()
        ),
        "so101_alignment_elapsed_s": decision.alignment_elapsed_s,
        "so101_anchor_joint_pos": (
            None if decision.so101_anchor is None else decision.so101_anchor.tolist()
        ),
        "pingti_anchor_joint_pos": (
            None if decision.pingti_anchor is None else decision.pingti_anchor.tolist()
        ),
        "human_joint_delta": (
            None if decision.human_delta is None else decision.human_delta.tolist()
        ),
    }




def decode_joint_chunk_for_execution(
    chunk: np.ndarray,
    query_joint_pos: np.ndarray,
    action_representation: str,
) -> np.ndarray:
    """Decode a model chunk into absolute robot joint targets."""
    actions = np.asarray(chunk, dtype=np.float64)
    anchor = np.asarray(query_joint_pos, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError(f"Expected action chunk shape (T,6), got {actions.shape}")
    if anchor.shape != (6,):
        raise ValueError(f"Expected query joint anchor shape (6,), got {anchor.shape}")
    if action_representation == ACTION_REPRESENTATION_JOINT:
        return actions.copy()
    if action_representation == ACTION_REPRESENTATION_JOINT_QUERY_DELTA:
        absolute = actions.copy()
        absolute[:, :5] += anchor[None, :5]
        return absolute
    raise ValueError(
        f"Unsupported PingTi joint action representation: {action_representation!r}"
    )

def update_stuck_counter(
    *,
    current_joint_pos: np.ndarray,
    safe_target: np.ndarray,
    previous_observed_q: np.ndarray | None,
    previous_counter: int,
    action: str,
    command_threshold: float,
    motion_threshold: float,
) -> tuple[int, float, float]:
    """Apply the SO100 joint-motion stuck heuristic in PingTi joint units."""
    current_q = np.asarray(current_joint_pos, dtype=np.float64)[:5]
    target_q = np.asarray(safe_target, dtype=np.float64)[:5]
    max_command_delta = float(np.max(np.abs(target_q - current_q)))
    observed_motion = (
        float(np.max(np.abs(current_q - previous_observed_q)))
        if previous_observed_q is not None
        else float("nan")
    )
    enabled = action not in ("none", "ignore")
    if (
        enabled
        and np.isfinite(observed_motion)
        and max_command_delta >= command_threshold
        and observed_motion <= motion_threshold
    ):
        counter = previous_counter + 1
    else:
        counter = 0
    return counter, max_command_delta, observed_motion


def run(args: argparse.Namespace) -> None:
    if args.camera is not None:
        args.top_camera = args.camera
    if args.camera_key is not None:
        args.top_camera_key = args.camera_key
    if args.max_joint_delta_deg is not None:
        args.max_joint_delta = args.max_joint_delta_deg
    if args.joint_limit_margin_deg is not None:
        args.joint_limit_margin = args.joint_limit_margin_deg
    if args.action_representation not in {
        ACTION_REPRESENTATION_JOINT,
        ACTION_REPRESENTATION_JOINT_QUERY_DELTA,
    }:
        raise ValueError(
            "PingTi rollout supports only 'joint' and 'joint_query_delta', got "
            f"{args.action_representation!r}"
        )
    if args.gamepad and args.so101_dagger:
        raise ValueError("Gamepad joint control and SO101 DAgger are mutually exclusive")

    if args.dry_run and args.enable_motors:
        raise ValueError("Use only one of --dry-run or --enable-motors.")
    dry_run = not args.enable_motors
    if args.query_frequency <= 0:
        raise ValueError("--query-frequency must be positive")
    if args.resampled_action_len < 0:
        raise ValueError("--resampled-action-len must be non-negative")
    if args.stuck_window <= 0:
        raise ValueError("--stuck-window must be positive")
    if args.stuck_command_threshold_deg < 0:
        raise ValueError("--stuck-command-threshold-deg must be non-negative")
    if args.stuck_motion_threshold_deg < 0:
        raise ValueError("--stuck-motion-threshold-deg must be non-negative")
    if args.gamepad:
        if len(args.gamepad_joint_speed) != 5 or any(
            value <= 0 for value in args.gamepad_joint_speed
        ):
            raise ValueError("--gamepad-joint-speed requires five positive values")
        if args.gamepad_gripper_speed <= 0:
            raise ValueError("--gamepad-gripper-speed must be positive")
    if args.so101_dagger:
        if args.so101_calibration_file is None:
            raise ValueError("--so101-calibration-file is required")
        for name, values in (
            ("--so101-align-speed", args.so101_align_speed),
            ("--so101-align-tolerance", args.so101_align_tolerance),
        ):
            if len(values) != 6 or any(value <= 0 for value in values):
                raise ValueError(f"{name} requires six positive values")
        if len(args.so101_delta_scale) != 6 or any(
            value == 0 for value in args.so101_delta_scale
        ):
            raise ValueError("--so101-delta-scale requires six non-zero values")
        if args.so101_align_stable_steps <= 0:
            raise ValueError("--so101-align-stable-steps must be positive")
        if args.so101_align_timeout_s <= 0:
            raise ValueError("--so101-align-timeout-s must be positive")
        if args.so101_limit_margin < 0:
            raise ValueError("--so101-limit-margin must be non-negative")
        if args.joint_min is None and args.joint_max is None and not args.use_degrees:
            args.joint_min = [-100.0] * 5
            args.joint_max = [100.0] * 5
            if args.joint_limit_margin == 0:
                args.joint_limit_margin = args.so101_limit_margin
    if args.resampled_action_len > 0 and args.action_start_index + args.query_frequency > args.resampled_action_len:
        raise ValueError("--action-start-index + --query-frequency must fit in --resampled-action-len")
    if args.video_fps is None:
        args.video_fps = args.frequency

    joint_min = None if args.joint_min is None else np.asarray(args.joint_min, dtype=np.float64)
    joint_max = None if args.joint_max is None else np.asarray(args.joint_max, dtype=np.float64)
    safety = JointSafety(
        max_joint_delta=args.max_joint_delta,
        max_gripper_delta=args.max_gripper_delta,
        gripper_min=args.gripper_min,
        gripper_max=args.gripper_max,
        joint_min=joint_min,
        joint_max=joint_max,
        joint_limit_margin=args.joint_limit_margin,
    )
    policy = SO100HPTPolicy(
        checkpoint=args.checkpoint,
        device=args.device,
        precision=args.precision,
        action_horizon=args.action_horizon,
        bgr_to_rgb=False,
        action_representation=args.action_representation,
        use_history_actions=args.use_history_actions,
    )
    if args.use_force_proxy is None:
        args.use_force_proxy = bool(
            (args.so101_dagger and args.record_dagger_zarr)
            or policy.expects_raw_state_key(JOINT_LOAD_RAW_KEY)
        )
    source = LivePingtiSource(args)
    action_queue: deque[np.ndarray] = deque()
    last_action_chunk: np.ndarray | None = None
    previous_observed_q: np.ndarray | None = None
    stuck_counter = 0
    log_path = None if args.no_log else build_log_path(args)
    top_video_path, wrist_video_path = build_video_paths(args)
    dagger_zarr_path = build_dagger_zarr_path(args)
    args.dagger_zarr_path = (
        None if dagger_zarr_path is None else str(dagger_zarr_path)
    )

    print(f"[pingti] checkpoint: {args.checkpoint}")
    print(f"[pingti] dry_run: {dry_run}  enable_motors: {args.enable_motors}")
    print(
        "[pingti] policy cameras: "
        f"{policy.expected_raw_camera_keys} "
        f"requires_wrist_image={policy.requires_wrist_image}"
    )
    print(
        f"[pingti] robot_type={args.robot_type} port={args.port} id={args.robot_id} "
        f"use_degrees={args.use_degrees} "
        f"keep_torque_on_disconnect={args.keep_torque_on_disconnect} "
        f"use_force_proxy={args.use_force_proxy}"
    )
    print(
        f"[pingti] top_camera={args.top_camera} rotate180={args.top_rotate_180} "
        f"wrist_camera={args.wrist_camera}"
    )
    print(
        f"[pingti] frequency={args.frequency} query_frequency={args.query_frequency} "
        f"resampled_action_len={args.resampled_action_len} blend_steps={args.rollout_blend_steps}"
    )
    print(
        f"[pingti] temporal_history={policy.uses_temporal_history} "
        f"history_horizon={policy.history_horizon} "
        f"history_stride={policy.history_stride} "
        f"history_buffer_horizon={policy.history_buffer_horizon} "
        f"history_actions_enabled={policy.history_actions_enabled} "
        f"history_encoder={policy.history_encoder_name}"
    )
    if args.max_ee_delta_m is not None or args.max_ik_pos_error_m is not None:
        print("[pingti] NOTE: EE/IK safety args are accepted for SO100 command compatibility but ignored for joint rollout.")
    print(f"[pingti] log_jsonl: {log_path}")
    print(f"[pingti] top_video: {top_video_path} wrist_video: {wrist_video_path}")
    if args.so101_dagger:
        print(
            f"[pingti] SO101 DAgger port={args.so101_port} "
            f"calibration={Path(args.so101_calibration_file).expanduser()} "
            f"zarr={dagger_zarr_path}"
        )
    if dry_run:
        if args.so101_dagger:
            print(
                "[pingti] motors are disabled; neither PingTi nor SO101 receives "
                "motion/torque commands"
            )
        else:
            print("[pingti] motors are disabled; add --enable-motors to send commands")

    gamepad_device: PygameGamepad | None = None
    gamepad_mapper: GamepadMapper | None = None
    gamepad_controller: FreezeAndCorrectController | None = None
    keyboard_device: TerminalKeyboard | None = None
    so101_source: SO101TemporaryLeader | None = None
    so101_controller: SO101DaggerController | None = None
    so101_joint_pos: np.ndarray | None = None
    if args.gamepad:
        mapping = GamepadMapping.load(args.gamepad_config)
        gamepad_device = PygameGamepad(
            device_index=args.gamepad_device_index,
            name_contains=args.gamepad_name_contains,
        )
        try:
            gamepad_device.connect()
            gamepad_mapper = GamepadMapper(mapping)
            # Validate every configured index before the arm is connected.
            initial_gamepad_state = gamepad_device.poll()
            if not initial_gamepad_state.connected:
                raise RuntimeError("Gamepad disconnected immediately after SDL initialization")
            gamepad_mapper.map(initial_gamepad_state)
        except Exception:
            gamepad_device.close()
            raise
        gamepad_controller = FreezeAndCorrectController(
            joint_speed=np.asarray(args.gamepad_joint_speed, dtype=np.float64),
            gripper_speed=args.gamepad_gripper_speed,
            start_mode=ControlMode(args.gamepad_start_mode),
            nominal_frequency=args.frequency,
        )
        args.gamepad_description = gamepad_device.description()
        print(
            f"[pingti] gamepad={args.gamepad_description} "
            f"config={Path(args.gamepad_config).expanduser()} "
            f"role=joint control start_mode={args.gamepad_start_mode}"
        )
    if args.so101_dagger:
        keyboard_device = TerminalKeyboard()
        so101_source = SO101TemporaryLeader(
            port=args.so101_port,
            calibration_file=args.so101_calibration_file,
            robot_id=args.so101_robot_id,
            use_degrees=args.use_degrees,
            command_enabled=not dry_run,
            keep_torque_on_disconnect=args.so101_keep_torque_on_disconnect,
            limit_margin=args.so101_limit_margin,
        )

    source_connected = False
    so101_connected = False
    last_safe_target: np.ndarray | None = None
    try:
        if keyboard_device is not None:
            keyboard_device.connect()
            print(
                "[pingti] keyboard: T/Space=align, Enter in READY=takeover, "
                "H=hold P=policy Q=abort"
            )
        if so101_source is not None:
            so101_joint_pos = so101_source.connect()
            so101_connected = True
            alignment_min, alignment_max = so101_source.limits()
            so101_controller = SO101DaggerController(
                alignment_speed=np.asarray(args.so101_align_speed, dtype=np.float64),
                alignment_tolerance=np.asarray(
                    args.so101_align_tolerance, dtype=np.float64
                ),
                delta_scale=np.asarray(args.so101_delta_scale, dtype=np.float64),
                alignment_stable_steps=args.so101_align_stable_steps,
                alignment_timeout_s=args.so101_align_timeout_s,
                nominal_frequency=args.frequency,
                use_degrees=args.use_degrees,
                start_mode=SO101DaggerMode(args.so101_start_mode),
                align_only=args.so101_align_only,
                alignment_min=alignment_min,
                alignment_max=alignment_max,
            )
            print(
                f"[pingti] SO101 connected q={np.round(so101_joint_pos, 2).tolist()} "
                f"torque={'enabled' if so101_source.torque_enabled else 'disabled'} "
                f"operating_modes={so101_source.operating_modes}"
            )
        source.connect(calibrate=args.calibrate)
        source_connected = True
        policy.reset_history()
        if args.warmup_iters > 0:
            warm_obs = source.observe()
            warm_state = current_joint_pos_from_observation(warm_obs)
            warm_extra_raw_states = policy_extra_raw_states_from_observation(policy, warm_obs)
            start = time.perf_counter()
            if policy.uses_temporal_history:
                policy.record_observation(
                    warm_obs["image"],
                    warm_state,
                    warm_extra_raw_states,
                    wrist_image=warm_obs.get("wrist_image"),
                )
                for _ in range(args.warmup_iters):
                    _ = policy.predict_from_history()
            else:
                for _ in range(args.warmup_iters):
                    _ = policy.predict(
                        warm_obs["image"],
                        warm_state,
                        warm_extra_raw_states,
                        wrist_image=warm_obs.get("wrist_image"),
                    )
            print(
                f"[pingti] warmed policy with {args.warmup_iters} iterations "
                f"in {(time.perf_counter() - start) * 1000.0:.1f} ms"
            )
            # Warm-up frames and dummy history must not leak into the episode.
            policy.reset_history()

        dagger_recorder_context = (
            nullcontext(None)
            if dagger_zarr_path is None
            else AtomicDaggerEpisodeRecorder(
                dagger_zarr_path,
                fps=round(args.frequency),
                task_name=args.dagger_task_name,
                task_description=args.dagger_task_description,
                metadata={
                    "collection_type": "so101_human_intervention_dagger",
                    "checkpoint": str(Path(args.checkpoint).expanduser()),
                    "action_representation": args.action_representation,
                    "dry_run": bool(dry_run),
                    "robot_type": args.robot_type,
                    "robot_id": args.robot_id,
                    "so101_robot_id": args.so101_robot_id,
                    "so101_calibration_file": str(
                        Path(args.so101_calibration_file).expanduser()
                    ),
                    "control_mode_encoding": {
                        "policy": 0,
                        "aligning": 1,
                        "takeover": 2,
                        "hold": 3,
                        "ready": 4,
                    },
                    "training_note": (
                        "cmd_joint_pos is the command actually accepted by the robot. "
                        "Use intervention_mask to select expert-labelled takeover frames; "
                        "policy/aligning/hold frames are temporal context, not expert labels."
                    ),
                },
            )
        )
        with JsonlLogger(log_path) as logger, AsyncDualVideoRecorder(
            top_video_path,
            wrist_video_path,
            fps=args.video_fps,
            codec=args.video_codec,
            queue_size=args.video_queue_size,
            every_n_steps=args.video_every_n_steps,
        ) as video_recorder, dagger_recorder_context as dagger_recorder, RateLoop(
            frequency=args.frequency,
            max_iterations=args.max_steps,
            verbose=args.verbose_rate,
        ) as loop:
            logger.write(
                rollout_start_record(
                    args,
                    dry_run=dry_run,
                    log_path=log_path,
                    top_video_path=top_video_path,
                    wrist_video_path=wrist_video_path,
                    policy=policy,
                )
            )
            for step in loop:
                loop_start = time.perf_counter()
                record = step_record_base(step, dry_run)
                obs_t = timed(source.observe)
                obs = obs_t.value
                current_joint_pos = current_joint_pos_from_observation(obs).astype(np.float64)
                current_joint_load = joint_load_from_observation(obs)
                extra_raw_states = policy_extra_raw_states_from_observation(policy, obs)
                if policy.uses_temporal_history:
                    history_encode_t = timed(
                        lambda: policy.record_observation(
                            obs["image"],
                            current_joint_pos,
                            extra_raw_states,
                            wrist_image=obs.get("wrist_image"),
                            timestamp=time.monotonic(),
                        )
                    )
                    record["history_encode_ms"] = history_encode_t.ms
                video_enqueued = video_recorder.enqueue(step, obs["image"], obs.get("wrist_image"))
                record.update(
                    {
                        "obs_ms": obs_t.ms,
                        "video_enqueued": video_enqueued,
                        "joint_pos": current_joint_pos.tolist(),
                        "joint_load": None
                        if current_joint_load is None
                        else current_joint_load.tolist(),
                        "policy_state": current_joint_pos.tolist(),
                        "policy_extra_raw_states": {
                            key: np.asarray(value, dtype=np.float64).tolist()
                            for key, value in extra_raw_states.items()
                        },
                    }
                )

                gamepad_command: JointGamepadCommand | None = None
                gamepad_decision = None
                gamepad_events: list[str] = []
                gamepad_mapping_error: str | None = None
                gamepad_queue_invalidated = False
                gamepad_stop_rollout = False
                so101_decision: SO101DaggerDecision | None = None
                operator_command: SO101OperatorCommand | None = None
                so101_command_result: dict[str, Any] | None = None
                if gamepad_controller is not None:
                    assert gamepad_device is not None and gamepad_mapper is not None
                    gamepad_command, gamepad_mapping_error = poll_mapped_gamepad(
                        gamepad_device,
                        gamepad_mapper,
                    )
                    gamepad_decision = gamepad_controller.update(
                        gamepad_command,
                        current_joint_pos,
                    )
                    if gamepad_decision.event is not None:
                        gamepad_events.append(gamepad_decision.event)
                    if gamepad_decision.invalidate_policy:
                        action_queue.clear()
                        last_action_chunk = None
                        stuck_counter = 0
                        gamepad_queue_invalidated = True
                    gamepad_stop_rollout = gamepad_decision.stop_rollout
                elif so101_controller is not None:
                    assert keyboard_device is not None
                    assert so101_source is not None and so101_joint_pos is not None
                    operator_command = keyboard_device.poll()
                    try:
                        so101_joint_pos = so101_source.read()
                        so101_decision = so101_controller.update(
                            operator_command,
                            current_joint_pos,
                            so101_joint_pos,
                            now=time.monotonic(),
                        )
                    except Exception as exc:
                        gamepad_mapping_error = f"SO101 read/control error: {exc}"
                        so101_decision = so101_controller.fail_safe(
                            current_joint_pos,
                            so101_joint_pos,
                            reason="so101_read_error",
                        )
                    try:
                        so101_command_result = so101_source.apply(
                            so101_decision.so101_target,
                            torque_enabled=so101_decision.so101_torque_enabled,
                        )
                    except Exception as exc:
                        gamepad_mapping_error = f"SO101 command error: {exc}"
                        so101_decision = so101_controller.fail_safe(
                            current_joint_pos,
                            so101_joint_pos,
                            reason="so101_command_error",
                        )
                    if so101_decision.event is not None:
                        gamepad_events.append(so101_decision.event)
                    if so101_decision.invalidate_policy:
                        action_queue.clear()
                        last_action_chunk = None
                        stuck_counter = 0
                        gamepad_queue_invalidated = True
                    gamepad_stop_rollout = so101_decision.stop_rollout

                manual_decision = (
                    so101_decision
                    if so101_decision is not None
                    else gamepad_decision
                )
                policy_control_enabled = (
                    manual_decision is None
                    or manual_decision.mode.value == ControlMode.POLICY.value
                )
                force_policy_query = bool(
                    manual_decision is not None
                    and manual_decision.force_policy_query
                )
                should_query = policy_control_enabled and (
                    force_policy_query
                    or step % args.query_frequency == 0
                    or not action_queue
                )
                if should_query:
                    if policy.uses_temporal_history:
                        infer_t = timed(policy.predict_from_history)
                    else:
                        infer_t = timed(
                            lambda: policy.predict(
                                obs["image"],
                                current_joint_pos,
                                extra_raw_states,
                                wrist_image=obs.get("wrist_image"),
                            )
                        )
                    prediction = infer_t.value
                    if args.resampled_action_len > 0:
                        model_action_chunk = resample_action_chunk(
                            prediction,
                            args.resampled_action_len,
                            ACTION_REPRESENTATION_JOINT,
                        )
                        action_chunk = decode_joint_chunk_for_execution(
                            model_action_chunk,
                            current_joint_pos,
                            args.action_representation,
                        )
                        pre_blend = action_chunk.copy()
                        action_chunk, blend_info = blend_replanned_chunk(
                            action_chunk,
                            last_action_chunk,
                            tail_start=args.action_start_index + args.query_frequency,
                            blend_steps=args.rollout_blend_steps,
                            dims=args.rollout_blend_dims,
                            action_representation=ACTION_REPRESENTATION_JOINT,
                        )
                        start = args.action_start_index
                        stop = start + args.query_frequency
                        selected = action_chunk[start:stop]
                        action_indices = np.arange(start, stop, dtype=int)
                        selection_mode = "resample"
                    else:
                        action_chunk = decode_joint_chunk_for_execution(
                            prediction,
                            current_joint_pos,
                            args.action_representation,
                        )
                        pre_blend = action_chunk
                        blend_info = {"applied": False, "steps_applied": 0}
                        action_indices = (
                            args.action_start_index
                            + np.arange(args.query_frequency) * args.action_stride
                        )
                        action_indices = action_indices[action_indices < prediction.shape[0]]
                        if len(action_indices) == 0:
                            raise ValueError("No action index left in predicted chunk")
                        selected = action_chunk[action_indices]
                        selection_mode = "stride"

                    action_queue.clear()
                    action_queue.extend(selected)
                    last_action_chunk = action_chunk.copy()
                    gripper_index = prediction.shape[1] - 1
                    record.update(
                        {
                            "query": True,
                            "inference_ms": infer_t.ms,
                            "pred_shape": list(prediction.shape),
                            "action_selection_mode": selection_mode,
                            "action_indices": action_indices.astype(int).tolist(),
                            "action_chunk_shape": list(action_chunk.shape),
                            "queued_actions": len(action_queue),
                            "rollout_blend_info": blend_info,
                            "pred_gripper_chunk_stats": numeric_sequence_stats(prediction[:, gripper_index]),
                            "action_chunk_gripper_stats": numeric_sequence_stats(
                                action_chunk[:, gripper_index]
                            ),
                            "pre_blend_action_chunk_first": pre_blend[0].tolist(),
                        }
                    )
                else:
                    record["query"] = False

                # Policy inference may block long enough for the operator to
                # request takeover. Poll again before any predicted action is sent.
                if should_query and (
                    gamepad_controller is not None or so101_controller is not None
                ):
                    if gamepad_controller is not None:
                        assert gamepad_device is not None and gamepad_mapper is not None
                        second_command, second_error = poll_mapped_gamepad(
                            gamepad_device,
                            gamepad_mapper,
                        )
                        gamepad_command = second_command
                        if second_error is not None:
                            gamepad_mapping_error = second_error
                        second_decision = gamepad_controller.update(
                            second_command,
                            current_joint_pos,
                        )
                        gamepad_decision = second_decision
                    else:
                        assert so101_controller is not None
                        assert keyboard_device is not None
                        assert so101_source is not None and so101_joint_pos is not None
                        operator_command = keyboard_device.poll()
                        try:
                            so101_joint_pos = so101_source.read()
                            second_decision = so101_controller.update(
                                operator_command,
                                current_joint_pos,
                                so101_joint_pos,
                                now=time.monotonic(),
                            )
                        except Exception as exc:
                            gamepad_mapping_error = (
                                f"SO101 read/control error after inference: {exc}"
                            )
                            second_decision = so101_controller.fail_safe(
                                current_joint_pos,
                                so101_joint_pos,
                                reason="so101_read_error",
                            )
                        so101_decision = second_decision
                        try:
                            so101_command_result = so101_source.apply(
                                second_decision.so101_target,
                                torque_enabled=second_decision.so101_torque_enabled,
                            )
                        except Exception as exc:
                            gamepad_mapping_error = (
                                f"SO101 command error after inference: {exc}"
                            )
                            second_decision = so101_controller.fail_safe(
                                current_joint_pos,
                                so101_joint_pos,
                                reason="so101_command_error",
                            )
                            so101_decision = second_decision
                    if second_decision.event is not None:
                        gamepad_events.append(second_decision.event)
                    if second_decision.invalidate_policy:
                        action_queue.clear()
                        last_action_chunk = None
                        stuck_counter = 0
                        gamepad_queue_invalidated = True
                        record[
                            "query_discarded_by_operator"
                            if so101_controller is not None
                            else "query_discarded_by_gamepad"
                        ] = True
                    gamepad_stop_rollout = (
                        gamepad_stop_rollout or second_decision.stop_rollout
                    )
                    manual_decision = second_decision

                policy_target: np.ndarray | None = None
                if (
                    manual_decision is not None
                    and manual_decision.mode.value != ControlMode.POLICY.value
                ):
                    if manual_decision.target is None:
                        raise RuntimeError(
                            f"Manual mode {manual_decision.mode.value} did not provide a target"
                        )
                    target = np.asarray(manual_decision.target, dtype=np.float64)
                else:
                    if not action_queue:
                        raise RuntimeError("Policy control is active but the action queue is empty")
                    target = np.asarray(action_queue.popleft(), dtype=np.float64)
                    policy_target = target.copy()

                if operator_command is not None and so101_decision is not None:
                    assert so101_joint_pos is not None
                    record.update(
                        so101_dagger_step_record(
                            operator_command,
                            so101_decision,
                            so101_joint_pos=so101_joint_pos,
                            events=gamepad_events,
                            input_error=gamepad_mapping_error,
                            queue_invalidated=gamepad_queue_invalidated,
                            so101_command_result=so101_command_result,
                        )
                    )
                elif gamepad_command is not None and gamepad_decision is not None:
                    record.update(
                        gamepad_step_record(
                            gamepad_command,
                            mode=gamepad_decision.mode,
                            events=gamepad_events,
                            mapping_error=gamepad_mapping_error,
                            queue_invalidated=gamepad_queue_invalidated,
                        )
                    )
                else:
                    record.update(
                        {
                            "control_mode": ControlMode.POLICY.value,
                            "intervention_mask": False,
                            "expert_action_available": False,
                            "policy_queue_invalidated": False,
                        }
                    )
                record["policy_target_joint_pos"] = (
                    None if policy_target is None else policy_target.tolist()
                )
                safe_target, safety_debug = safety.clip(current_joint_pos, target)
                last_safe_target = safe_target.copy()
                stuck_counter, max_joint_command_delta, observed_joint_motion = (
                    update_stuck_counter(
                        current_joint_pos=current_joint_pos,
                        safe_target=safe_target,
                        previous_observed_q=previous_observed_q,
                        previous_counter=stuck_counter,
                        action=args.stuck_action,
                        command_threshold=args.stuck_command_threshold_deg,
                        motion_threshold=args.stuck_motion_threshold_deg,
                    )
                )
                record.update(
                    {
                        "target_joint_pos": target.tolist(),
                        "safe_joint_pos": safe_target.tolist(),
                        "target_delta": (target - current_joint_pos).tolist(),
                        "safe_delta": (safe_target - current_joint_pos).tolist(),
                        "safety": safety_debug,
                        "max_joint_command_delta": max_joint_command_delta,
                        "observed_joint_motion_since_last": observed_joint_motion,
                        "stuck_counter": stuck_counter,
                    }
                )
                if dry_run:
                    sent = {"dry_run": True}
                else:
                    sent = source.send(safe_target)
                record["sent_action"] = sent
                executed_action, executed_action_source = sent_joint_action(
                    sent,
                    safe_target,
                )
                record["executed_joint_pos"] = executed_action.tolist()
                record["executed_action_source"] = executed_action_source
                if gamepad_controller is not None:
                    gamepad_controller.acknowledge_executed(executed_action)
                if policy.history_actions_enabled:
                    policy.record_executed_action(executed_action)
                    record["history_action"] = executed_action.tolist()
                    record["history_action_source"] = executed_action_source
                if dagger_recorder is not None:
                    if current_joint_load is None:
                        raise RuntimeError(
                            "SO101 DAgger Zarr recording requires PingTi joint load. "
                            "Enable --use-force-proxy."
                        )
                    if so101_joint_pos is None:
                        raise RuntimeError(
                            "SO101 DAgger Zarr recording requires a leader position"
                        )
                    mode_id = {
                        "policy": 0,
                        "aligning": 1,
                        "takeover": 2,
                        "hold": 3,
                        "ready": 4,
                    }[record["control_mode"]]
                    intervention = bool(record["intervention_mask"])
                    policy_command = (
                        np.full(6, np.nan, dtype=np.float32)
                        if policy_target is None
                        else policy_target.astype(np.float32)
                    )
                    human_command = (
                        executed_action.astype(np.float32)
                        if intervention
                        else np.full(6, np.nan, dtype=np.float32)
                    )
                    human_delta = record.get("human_joint_delta")
                    dagger_recorder.add_frame(
                        images={
                            "images.front_1": np.asarray(
                                obs["image"], dtype=np.uint8
                            ),
                            "images.front_2": np.asarray(
                                obs["wrist_image"], dtype=np.uint8
                            ),
                        },
                        numeric={
                            "obs_joint_pos": current_joint_pos.astype(np.float32),
                            "obs_joint_load": current_joint_load.astype(np.float32),
                            "cmd_joint_pos": executed_action.astype(np.float32),
                            "policy_cmd_joint_pos": policy_command,
                            "human_cmd_joint_pos": human_command,
                            "so101_joint_pos": so101_joint_pos.astype(np.float32),
                            "human_joint_delta": (
                                np.full(6, np.nan, dtype=np.float32)
                                if human_delta is None
                                else np.asarray(human_delta, dtype=np.float32)
                            ),
                            "intervention_mask": np.asarray(
                                [intervention], dtype=np.uint8
                            ),
                            "expert_action_available": np.asarray(
                                [intervention], dtype=np.uint8
                            ),
                            "control_mode_id": np.asarray([mode_id], dtype=np.int8),
                            "policy_queue_invalidated": np.asarray(
                                [record["policy_queue_invalidated"]], dtype=np.uint8
                            ),
                            "frame_index": np.asarray([step], dtype=np.int64),
                            "timestamp_s": np.asarray([time.time()], dtype=np.float64),
                        },
                    )
                record["loop_ms"] = (time.perf_counter() - loop_start) * 1000.0
                logger.write(record)
                previous_observed_q = current_joint_pos[:5].copy()

                if step % args.print_every == 0:
                    gamepad_status = ""
                    if gamepad_controller is not None:
                        gamepad_status = (
                            f" gamepad_axes={np.round(record['gamepad_raw_axes'], 2).tolist()}"
                            f" buttons={record['gamepad_pressed_buttons']}"
                            f" deadman={record['gamepad_deadman']}"
                            f" resume={record['gamepad_resume']}"
                            f" abort={record['gamepad_abort']}"
                        )
                    elif so101_controller is not None:
                        alignment_status = ""
                        if record["control_mode"] == SO101DaggerMode.ALIGNING.value:
                            alignment_status = (
                                f" align_err={np.round(record['so101_alignment_error'], 2).tolist()}"
                                f" align_s={record['so101_alignment_elapsed_s']:.1f}"
                            )
                        gamepad_status = (
                            f" so101={np.round(record['so101_joint_pos'], 2).tolist()}"
                            f" takeover={record['keyboard_takeover_latched']}"
                            f" torque={record['so101_torque_enabled']}"
                            f"{alignment_status}"
                        )
                    print(
                        f"[pingti] step={step:05d} q={np.round(current_joint_pos, 2).tolist()} "
                        f"target={np.round(target, 2).tolist()} safe={np.round(safe_target, 2).tolist()} "
                        f"mode={record['control_mode']} query={record['query']} "
                        f"loop_ms={record['loop_ms']:.1f}{gamepad_status}"
                    )
                if gamepad_events:
                    input_status = (
                        f"keys={record['keyboard_events']}"
                        if so101_controller is not None
                        else (
                            f"axes={np.round(record['gamepad_raw_axes'], 2).tolist()} "
                            f"buttons={record['gamepad_pressed_buttons']}"
                        )
                    )
                    print(
                        f"[pingti] control_event={gamepad_events} "
                        f"mode={record['control_mode']} {input_status}"
                    )
                    if "so101_alignment_ready" in gamepad_events:
                        print(
                            "[pingti] SO101 aligned; torque remains ON. Press "
                            "Enter to release torque and enter TAKEOVER, "
                            "or H to cancel."
                        )
                if gamepad_stop_rollout:
                    reason = gamepad_events[-1] if gamepad_events else "gamepad_error"
                    print(f"[pingti] stopping rollout after safe hold: {reason}")
                    break
                if stuck_counter >= args.stuck_window:
                    msg = (
                        f"[pingti] stuck detected for {stuck_counter} steps: "
                        f"cmd={max_joint_command_delta:.2f} "
                        f"observed_motion={observed_joint_motion:.2f}"
                    )
                    if args.stuck_action == "stop":
                        print(msg + "; stopping rollout")
                        break
                    if args.stuck_action == "warn":
                        print(msg)
            logger.write(
                {
                    **step_record_base(args.max_steps, dry_run),
                    "event": "rollout_end",
                    "video": video_recorder.summary(),
                    "dagger_zarr_path": (
                        None if dagger_zarr_path is None else str(dagger_zarr_path)
                    ),
                    "dagger_zarr_frames": (
                        0 if dagger_recorder is None else dagger_recorder.frames_written
                    ),
                }
            )
        if args.post_rollout_hold_s > 0 and not dry_run and last_safe_target is not None:
            hold_until = time.perf_counter() + float(args.post_rollout_hold_s)
            period = 1.0 / max(float(args.frequency), 1e-6)
            print(f"[pingti] holding final target for {args.post_rollout_hold_s:.2f}s")
            while time.perf_counter() < hold_until:
                source.send(last_safe_target)
                time.sleep(period)
    finally:
        if source_connected:
            source.disconnect()
        if so101_connected and so101_source is not None:
            so101_source.disconnect()
        if gamepad_device is not None:
            gamepad_device.close()
        if keyboard_device is not None:
            keyboard_device.close()


def parse_args(
    *,
    gamepad_entrypoint: bool = False,
    so101_dagger_entrypoint: bool = False,
) -> argparse.Namespace:
    if gamepad_entrypoint and so101_dagger_entrypoint:
        raise ValueError("Only one manual-control entry point may be selected")
    parser = argparse.ArgumentParser(
        description="Roll out an EgoVerse HPT joint policy on a PingTi follower arm."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to the trained Lightning checkpoint.")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument(
        "--robot-type",
        default=DEFAULT_ROBOT_TYPE,
        choices=("pingti_lite_follower", "pingti_follower"),
    )
    parser.add_argument("--robot-id", default=DEFAULT_ROBOT_ID)
    parser.add_argument("--calibration-dir", default=None)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Allow interactive calibration if needed. Defaults to using existing calibration only.",
    )
    parser.add_argument(
        "--use-degrees",
        action="store_true",
        help="Use degree-normalized PingTi joints. Leave unset for datasets collected with the shown teleop command.",
    )
    parser.add_argument(
        "--keep-torque-on-disconnect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep motors powered when the script disconnects. This is the safe default for PingTi.",
    )
    parser.add_argument(
        "--disable-torque-on-disconnect",
        action="store_false",
        dest="keep_torque_on_disconnect",
        help="Explicitly power off motors on disconnect. Use only when the arm is physically supported.",
    )
    parser.add_argument("--lerobot-max-relative-target", type=float, default=None)
    parser.add_argument(
        "--use-force-proxy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Read Present_Load from PingTi motors. Defaults to auto: enabled when the "
            "checkpoint expects observations.state.joint_load."
        ),
    )
    parser.add_argument(
        "--action-filter-type",
        default="none",
        choices=("none", "lowpass", "moving_average", "adaptive"),
    )
    parser.add_argument("--action-filter-alpha", type=float, default=0.3)
    parser.add_argument("--action-filter-window-size", type=int, default=3)
    parser.add_argument("--action-filter-adaptation-threshold", type=float, default=0.1)

    parser.add_argument("--top-camera", default=DEFAULT_TOP_CAMERA)
    parser.add_argument("--wrist-camera", default=DEFAULT_WRIST_CAMERA)
    parser.add_argument("--top-camera-key", default=DEFAULT_TOP_CAMERA_KEY)
    parser.add_argument("--wrist-camera-key", default=DEFAULT_WRIST_CAMERA_KEY)
    parser.add_argument("--camera-type", default="opencv", choices=("opencv",), help="SO100 command compatibility.")
    parser.add_argument("--camera", default=None, help="Alias for --top-camera.")
    parser.add_argument("--camera-key", default=None, help="Alias for --top-camera-key.")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-fourcc", default=None)
    parser.add_argument("--top-rotate-180", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wrist-rotate-180", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument(
        "--action-representation",
        default=ACTION_REPRESENTATION_JOINT,
        choices=(
            ACTION_REPRESENTATION_JOINT,
            ACTION_REPRESENTATION_JOINT_QUERY_DELTA,
        ),
        help=(
            "Checkpoint action semantics: absolute joint targets or query-anchored "
            "arm-joint deltas with an absolute gripper target."
        ),
    )
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument(
        "--use-history-actions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include executed-action history when the checkpoint was trained with it. "
            "Camera-only history checkpoints automatically leave this disabled."
        ),
    )
    parser.set_defaults(
        gamepad=bool(gamepad_entrypoint),
        so101_dagger=bool(so101_dagger_entrypoint),
        gamepad_config=str(DEFAULT_GAMEPAD_CONFIG),
        gamepad_device_index=0,
        gamepad_name_contains=None,
        gamepad_start_mode=ControlMode.HOLD.value,
        gamepad_joint_speed=list(DEFAULT_TELEOP_JOINT_SPEED),
        gamepad_gripper_speed=DEFAULT_TELEOP_GRIPPER_SPEED,
        so101_port="/dev/ttyACM0",
        so101_robot_id=None,
        so101_calibration_file=None,
        so101_keep_torque_on_disconnect=True,
        so101_start_mode=SO101DaggerMode.HOLD.value,
        so101_align_speed=DEFAULT_ALIGNMENT_SPEED.tolist(),
        so101_align_tolerance=DEFAULT_ALIGNMENT_TOLERANCE.tolist(),
        so101_align_stable_steps=5,
        so101_align_timeout_s=30.0,
        so101_align_only=False,
        so101_delta_scale=[1.0] * 6,
        so101_limit_margin=2.0,
        record_dagger_zarr=False,
        dagger_zarr_root="logs/pingti_hpt/dagger_episodes",
        dagger_zarr_path=None,
        dagger_task_name="pick_apricot",
        dagger_task_description="Pick the target apricot without colliding with branches.",
    )
    if gamepad_entrypoint:
        parser.add_argument(
            "--gamepad-config",
            default=str(DEFAULT_GAMEPAD_CONFIG),
            help="JSON mapping produced by egomimic.robot.gamepad_calibrate.",
        )
        parser.add_argument("--gamepad-device-index", type=int, default=0)
        parser.add_argument(
            "--gamepad-name-contains",
            default=None,
            help="Select the first SDL controller whose name contains this text.",
        )
    if gamepad_entrypoint:
        parser.add_argument(
            "--gamepad-start-mode",
            choices=(ControlMode.HOLD.value, ControlMode.POLICY.value),
            default=ControlMode.HOLD.value,
        )
        parser.add_argument(
            "--gamepad-joint-speed",
            nargs=5,
            type=float,
            default=list(DEFAULT_TELEOP_JOINT_SPEED),
            metavar=("J1", "J2", "J3", "J4", "J5"),
            help=(
                "Full-stick/full-RT manual velocity caps in PingTi units/s. Defaults "
                "to active-frame medians from the 404-episode leader-arm dataset."
            ),
        )
        parser.add_argument(
            "--gamepad-gripper-speed",
            type=float,
            default=DEFAULT_TELEOP_GRIPPER_SPEED,
            help=(
                "Full-button/full-RT gripper velocity cap in PingTi units/s. Defaults "
                "to the active-frame median from leader-arm demonstrations."
            ),
        )
    if so101_dagger_entrypoint:
        parser.add_argument(
            "--so101-port",
            default="/dev/ttyACM0",
            help="Serial port of the SO101 temporary leader.",
        )
        parser.add_argument(
            "--so101-calibration-file",
            required=True,
            help="Existing calibration JSON for this physical SO101 follower.",
        )
        parser.add_argument(
            "--so101-robot-id",
            default=None,
            help="Defaults to the SO101 calibration filename stem.",
        )
        parser.add_argument(
            "--so101-keep-torque-on-disconnect",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Hold the SO101 at its final position after disconnecting.",
        )
        parser.add_argument(
            "--so101-start-mode",
            choices=(SO101DaggerMode.HOLD.value, SO101DaggerMode.POLICY.value),
            default=SO101DaggerMode.HOLD.value,
        )
        parser.add_argument(
            "--so101-align-speed",
            nargs=6,
            type=float,
            default=DEFAULT_ALIGNMENT_SPEED.tolist(),
            metavar=("J1", "J2", "J3", "J4", "J5", "GRIPPER"),
            help=(
                "Automatic SO101 alignment velocity caps. Defaults to active-frame "
                "leader demonstration medians."
            ),
        )
        parser.add_argument(
            "--so101-align-tolerance",
            nargs=6,
            type=float,
            default=DEFAULT_ALIGNMENT_TOLERANCE.tolist(),
            metavar=("J1", "J2", "J3", "J4", "J5", "GRIPPER"),
        )
        parser.add_argument("--so101-align-stable-steps", type=int, default=5)
        parser.add_argument("--so101-align-timeout-s", type=float, default=30.0)
        parser.add_argument(
            "--so101-align-only",
            action="store_true",
            help=(
                "Validate powered alignment but do not release SO101 torque or "
                "enter takeover."
            ),
        )
        parser.add_argument(
            "--so101-delta-scale",
            nargs=6,
            type=float,
            default=[1.0] * 6,
            metavar=("J1", "J2", "J3", "J4", "J5", "GRIPPER"),
            help="Scale/sign applied to anchored SO101 joint deltas.",
        )
        parser.add_argument(
            "--so101-limit-margin",
            type=float,
            default=2.0,
            help="SO101 and normalized PingTi joint-limit margin.",
        )
        parser.add_argument(
            "--record-dagger-zarr",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Write a timestamped EgoVerse Zarr episode (enabled by default).",
        )
        parser.add_argument(
            "--dagger-zarr-root",
            default="logs/pingti_hpt/dagger_episodes",
        )
        parser.add_argument(
            "--dagger-zarr-path",
            default=None,
            help="Exact output .zarr path; overrides --dagger-zarr-root.",
        )
        parser.add_argument("--dagger-task-name", default="pick_apricot")
        parser.add_argument(
            "--dagger-task-description",
            default="Pick the target apricot without colliding with branches.",
        )
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--query-frequency", type=int, default=DEFAULT_QUERY_FREQUENCY)
    parser.add_argument("--resampled-action-len", type=int, default=DEFAULT_RESAMPLED_ACTION_LEN)
    parser.add_argument("--action-start-index", type=int, default=0)
    parser.add_argument("--action-stride", type=int, default=1)
    parser.add_argument("--rollout-blend-steps", type=int, default=5)
    parser.add_argument("--rollout-blend-dims", choices=("pose", "all"), default="all")
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--warmup-iters", type=int, default=1)

    parser.add_argument("--max-joint-delta", type=float, default=8.0)
    parser.add_argument("--max-joint-delta-deg", type=float, default=None, help="Alias for --max-joint-delta.")
    parser.add_argument("--max-gripper-delta", type=float, default=8.0)
    parser.add_argument("--gripper-min", type=float, default=0.0)
    parser.add_argument("--gripper-max", type=float, default=100.0)
    parser.add_argument("--joint-min", nargs=5, type=float, default=None)
    parser.add_argument("--joint-max", nargs=5, type=float, default=None)
    parser.add_argument("--joint-limit-margin", type=float, default=0.0)
    parser.add_argument("--joint-limit-margin-deg", type=float, default=None, help="Alias for --joint-limit-margin.")
    parser.add_argument("--max-ee-delta-m", type=float, default=None, help="Ignored; SO100 command compatibility.")
    parser.add_argument("--max-ik-pos-error-m", type=float, default=None, help="Ignored; SO100 command compatibility.")
    parser.add_argument(
        "--stuck-action",
        default="warn",
        choices=("none", "warn", "stop", "ignore"),
        help=(
            "Warn or stop when arm-joint commands remain non-trivial but observed "
            "joints stop moving. 'ignore' is a backward-compatible alias for 'none'."
        ),
    )
    parser.add_argument("--stuck-window", type=int, default=30)
    parser.add_argument("--stuck-command-threshold-deg", type=float, default=1.0)
    parser.add_argument("--stuck-motion-threshold-deg", type=float, default=0.05)
    parser.add_argument("--post-rollout-hold-s", type=float, default=0.0)

    parser.add_argument(
        "--enable-motors",
        action="store_true",
        help="Actually send actions to the PingTi arm. Default is dry-run.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run.")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--log-jsonl", default=None)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-path", default=None, help="Top-camera rollout video path.")
    parser.add_argument("--wrist-video-path", default=None)
    parser.add_argument("--video-fps", type=float, default=None)
    parser.add_argument("--video-codec", default="mp4v")
    parser.add_argument("--video-queue-size", type=int, default=128)
    parser.add_argument("--video-every-n-steps", type=int, default=1)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--verbose-rate", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
