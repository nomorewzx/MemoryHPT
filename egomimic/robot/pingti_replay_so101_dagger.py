#!/usr/bin/env python3
"""Validate, visualize, and safely replay one SO101 DAgger Zarr episode.

Offline validation and an annotated dual-camera MP4 are the defaults. Hardware
is never opened unless ``--hardware`` is supplied, and commands are never sent
unless ``--enable-motors`` is supplied as well.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

try:
    import zarr
except ImportError:  # pragma: no cover
    zarr = None

from egomimic.robot.pingti_hpt_joint_receding_rollout import (
    DEFAULT_ROBOT_TYPE,
    JointSafety,
    LivePingtiSource,
)
from egomimic.robot.robot_utils import RateLoop
from egomimic.robot.so100_hpt_receding_rollout import (
    JsonlLogger,
    decode_jpeg_value,
    step_record_base,
)
from egomimic.robot.so101_dagger import TerminalKeyboard


MODE_NAMES = {
    0: "policy",
    1: "aligning",
    2: "takeover",
    3: "hold",
    4: "ready",
}
VECTOR_KEYS = (
    "obs_joint_pos",
    "obs_joint_load",
    "cmd_joint_pos",
    "policy_cmd_joint_pos",
    "human_cmd_joint_pos",
    "so101_joint_pos",
    "human_joint_delta",
)
SCALAR_KEYS = (
    "intervention_mask",
    "expert_action_available",
    "control_mode_id",
    "policy_queue_invalidated",
    "frame_index",
    "timestamp_s",
)
IMAGE_KEYS = ("images.front_1", "images.front_2")
DEFAULT_ROBOT_ID = "bimanual_pingti_follower_right"


@dataclass(frozen=True)
class DaggerValidationSummary:
    total_frames: int
    fps: float
    mode_counts: dict[str, int]
    intervention_segments: tuple[tuple[int, int], ...]
    max_action_step: tuple[float, ...]
    warnings: tuple[str, ...]


def contiguous_true_segments(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return half-open ``(start, stop)`` runs from a one-dimensional mask."""
    values = np.asarray(mask, dtype=bool).reshape(-1)
    padded = np.pad(values.astype(np.int8), (1, 1))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return tuple((int(start), int(stop)) for start, stop in zip(starts, stops))


def _row_availability(array: np.ndarray, key: str) -> np.ndarray:
    finite = np.isfinite(array)
    complete = np.all(finite, axis=1)
    empty = np.all(~finite, axis=1)
    if not np.all(complete | empty):
        rows = np.flatnonzero(~(complete | empty))[:10].tolist()
        raise ValueError(f"{key} contains partially finite rows at {rows}")
    return complete


def validate_dagger_numeric(
    arrays: dict[str, np.ndarray],
    attrs: dict[str, Any],
    *,
    require_intervention: bool = True,
) -> DaggerValidationSummary:
    if attrs.get("collection_type") != "so101_human_intervention_dagger":
        raise ValueError(
            "metadata collection_type must be 'so101_human_intervention_dagger'"
        )
    if attrs.get("embodiment") not in (None, "so100_singlearm"):
        raise ValueError(
            f"Unexpected embodiment metadata: {attrs.get('embodiment')!r}"
        )
    missing = [key for key in (*VECTOR_KEYS, *SCALAR_KEYS) if key not in arrays]
    if missing:
        raise KeyError(f"Missing required DAgger arrays: {missing}")

    obs = np.asarray(arrays["obs_joint_pos"])
    if obs.ndim != 2 or obs.shape[1] != 6 or obs.shape[0] == 0:
        raise ValueError(f"obs_joint_pos must have shape (T, 6), got {obs.shape}")
    total_frames = int(obs.shape[0])

    for key in VECTOR_KEYS:
        value = np.asarray(arrays[key])
        if value.shape != (total_frames, 6):
            raise ValueError(f"{key} must have shape {(total_frames, 6)}, got {value.shape}")
    for key in SCALAR_KEYS:
        value = np.asarray(arrays[key])
        if value.shape not in ((total_frames,), (total_frames, 1)):
            raise ValueError(
                f"{key} must have shape {(total_frames,)} or {(total_frames, 1)}, got {value.shape}"
            )

    for key in ("obs_joint_pos", "obs_joint_load", "cmd_joint_pos", "so101_joint_pos"):
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError(f"{key} contains NaN or Inf")

    intervention = np.asarray(arrays["intervention_mask"]).reshape(-1)
    expert = np.asarray(arrays["expert_action_available"]).reshape(-1)
    if not np.all(np.isin(intervention, (0, 1))):
        raise ValueError("intervention_mask must contain only 0 or 1")
    if not np.array_equal(intervention, expert):
        raise ValueError("expert_action_available must equal intervention_mask")
    intervention_bool = intervention.astype(bool)

    modes = np.asarray(arrays["control_mode_id"]).reshape(-1).astype(np.int64)
    unknown_modes = sorted(set(modes.tolist()) - set(MODE_NAMES))
    if unknown_modes:
        raise ValueError(f"Unknown control_mode_id values: {unknown_modes}")
    if not np.array_equal(intervention_bool, modes == 2):
        raise ValueError("intervention_mask must be true exactly on takeover frames")

    human_available = _row_availability(
        np.asarray(arrays["human_cmd_joint_pos"]), "human_cmd_joint_pos"
    )
    if not np.array_equal(human_available, intervention_bool):
        raise ValueError("human_cmd_joint_pos must be finite exactly on intervention frames")
    delta_available = _row_availability(
        np.asarray(arrays["human_joint_delta"]), "human_joint_delta"
    )
    if not np.array_equal(delta_available, intervention_bool):
        raise ValueError("human_joint_delta must be finite exactly on intervention frames")
    policy_available = _row_availability(
        np.asarray(arrays["policy_cmd_joint_pos"]), "policy_cmd_joint_pos"
    )
    if not np.array_equal(policy_available, modes == 0):
        raise ValueError("policy_cmd_joint_pos must be finite exactly on policy frames")

    frame_index = np.asarray(arrays["frame_index"]).reshape(-1).astype(np.int64)
    if not np.array_equal(frame_index, np.arange(total_frames, dtype=np.int64)):
        raise ValueError("frame_index must be contiguous and start at zero")
    timestamp = np.asarray(arrays["timestamp_s"]).reshape(-1).astype(np.float64)
    if not np.all(np.isfinite(timestamp)) or np.any(np.diff(timestamp) <= 0):
        raise ValueError("timestamp_s must be finite and strictly increasing")

    metadata_frames = attrs.get("total_frames")
    if metadata_frames is not None and int(metadata_frames) != total_frames:
        raise ValueError(
            f"metadata total_frames={metadata_frames} does not match arrays={total_frames}"
        )
    fps = float(attrs.get("fps", 30.0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid fps metadata: {fps}")

    segments = contiguous_true_segments(intervention_bool)
    if require_intervention and not segments:
        raise ValueError("Episode contains no takeover/intervention frames")

    action = np.asarray(arrays["cmd_joint_pos"], dtype=np.float64)
    max_action_step = (
        np.zeros(6, dtype=np.float64)
        if total_frames < 2
        else np.max(np.abs(np.diff(action, axis=0)), axis=0)
    )
    warnings: list[str] = []
    if np.any(max_action_step[:5] > 10.0 + 1e-4):
        warnings.append("Recorded arm command contains a step larger than 10 normalized units")
    if max_action_step[5] > 30.0 + 1e-4:
        warnings.append("Recorded gripper command contains a step larger than 30 normalized units")

    counts = Counter(MODE_NAMES[int(mode)] for mode in modes)
    return DaggerValidationSummary(
        total_frames=total_frames,
        fps=fps,
        mode_counts={name: int(counts.get(name, 0)) for name in MODE_NAMES.values()},
        intervention_segments=segments,
        max_action_step=tuple(float(value) for value in max_action_step),
        warnings=tuple(warnings),
    )


class SO101DaggerEpisode:
    def __init__(self, path: str | Path, *, require_intervention: bool = True):
        if zarr is None:
            raise ImportError("zarr is required; use the lerobot_py312 environment")
        self.path = Path(path).expanduser().resolve()
        if ".inprogress-" in self.path.name:
            raise ValueError(f"Refusing incomplete episode {self.path}")
        if not self.path.is_dir() or self.path.suffix != ".zarr":
            raise FileNotFoundError(f"Expected a complete .zarr directory: {self.path}")
        self.group = zarr.open_group(str(self.path), mode="r")
        missing_images = [key for key in IMAGE_KEYS if key not in self.group]
        if missing_images:
            raise KeyError(f"Missing required DAgger images: {missing_images}")
        arrays = {
            key: np.asarray(self.group[key])
            for key in (*VECTOR_KEYS, *SCALAR_KEYS)
            if key in self.group
        }
        self.attrs = dict(self.group.attrs)
        self.summary = validate_dagger_numeric(
            arrays,
            self.attrs,
            require_intervention=require_intervention,
        )
        self.arrays = arrays
        for key in IMAGE_KEYS:
            if self.group[key].shape != (self.summary.total_frames,):
                raise ValueError(
                    f"{key} must have shape {(self.summary.total_frames,)}, got {self.group[key].shape}"
                )
        sample_indices = sorted({0, self.summary.total_frames // 2, self.summary.total_frames - 1})
        for key in IMAGE_KEYS:
            for index in sample_indices:
                image = self.image(key, index)
                if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                    raise ValueError(f"Invalid decoded {key}[{index}] image: {image.shape} {image.dtype}")

    def image(self, key: str, index: int) -> np.ndarray:
        return np.asarray(decode_jpeg_value(self.group[key][index]), dtype=np.uint8)

    @property
    def intervention_mask(self) -> np.ndarray:
        return np.asarray(self.arrays["intervention_mask"]).reshape(-1).astype(bool)

    @property
    def modes(self) -> np.ndarray:
        return np.asarray(self.arrays["control_mode_id"]).reshape(-1).astype(np.int64)

    def selected_range(
        self,
        *,
        scope: str,
        intervention_index: int,
        context_before_s: float,
        context_after_s: float,
        start_frame: int | None,
        end_frame: int | None,
    ) -> tuple[int, int]:
        if scope == "full":
            start, stop = 0, self.summary.total_frames
        else:
            segments = self.summary.intervention_segments
            if not 0 <= intervention_index < len(segments):
                raise IndexError(
                    f"--intervention-index {intervention_index} is invalid; "
                    f"episode has {len(segments)} segment(s)"
                )
            start, stop = segments[intervention_index]
            start -= int(round(context_before_s * self.summary.fps))
            stop += int(round(context_after_s * self.summary.fps))
            start = max(0, start)
            stop = min(self.summary.total_frames, stop)
        if start_frame is not None:
            start = max(start, int(start_frame))
        if end_frame is not None:
            stop = min(stop, int(end_frame))
        if not 0 <= start < stop <= self.summary.total_frames:
            raise ValueError(f"Invalid selected range [{start}, {stop})")
        return start, stop


def print_summary(episode: SO101DaggerEpisode, start: int, stop: int) -> None:
    summary = episode.summary
    print(f"[dagger-replay] VALID episode={episode.path}")
    print(
        f"[dagger-replay] frames={summary.total_frames} fps={summary.fps:g} "
        f"duration={summary.total_frames / summary.fps:.2f}s modes={summary.mode_counts}"
    )
    segment_text = [
        {
            "index": index,
            "frames": [segment_start, segment_stop],
            "duration_s": round((segment_stop - segment_start) / summary.fps, 3),
        }
        for index, (segment_start, segment_stop) in enumerate(summary.intervention_segments)
    ]
    print(f"[dagger-replay] interventions={json.dumps(segment_text)}")
    print(
        f"[dagger-replay] selected=[{start}, {stop}) "
        f"duration={(stop - start) / summary.fps:.2f}s"
    )
    print(
        "[dagger-replay] max recorded action step="
        f"{np.round(summary.max_action_step, 3).tolist()}"
    )
    for warning in summary.warnings:
        print(f"[dagger-replay] WARNING: {warning}")


def _fit_height(image: np.ndarray, height: int, cv2_module: Any) -> np.ndarray:
    if image.shape[0] == height:
        return image
    width = max(1, int(round(image.shape[1] * height / image.shape[0])))
    return cv2_module.resize(image, (width, height), interpolation=cv2_module.INTER_AREA)


def render_offline_video(
    episode: SO101DaggerEpisode,
    *,
    start: int,
    stop: int,
    output_path: Path,
    fps: float,
    codec: str,
    print_every: int,
) -> Path:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("opencv-python is required for offline replay video") from exc

    if len(codec) != 4:
        raise ValueError("--video-codec must contain exactly four characters")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite replay video {output_path}")

    first_top = episode.image(IMAGE_KEYS[0], start)
    first_wrist = episode.image(IMAGE_KEYS[1], start)
    height = max(first_top.shape[0], first_wrist.shape[0])
    first_top = _fit_height(first_top, height, cv2)
    first_wrist = _fit_height(first_wrist, height, cv2)
    header_height = 78
    output_size = (first_top.shape[1] + first_wrist.shape[1], height + header_height)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*codec),
        float(fps),
        output_size,
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    obs = np.asarray(episode.arrays["obs_joint_pos"])
    cmd = np.asarray(episode.arrays["cmd_joint_pos"])
    so101 = np.asarray(episode.arrays["so101_joint_pos"])
    try:
        for ordinal, frame in enumerate(range(start, stop)):
            top = _fit_height(episode.image(IMAGE_KEYS[0], frame), height, cv2)
            wrist = _fit_height(episode.image(IMAGE_KEYS[1], frame), height, cv2)
            canvas = np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)
            canvas[header_height:, : top.shape[1]] = top
            canvas[header_height:, top.shape[1] :] = wrist
            mode = MODE_NAMES[int(episode.modes[frame])]
            intervention = bool(episode.intervention_mask[frame])
            color = (255, 80, 80) if intervention else (255, 255, 255)
            lines = (
                f"frame={frame}/{episode.summary.total_frames - 1} mode={mode} intervention={int(intervention)}",
                f"PingTi obs={np.round(obs[frame], 1).tolist()} cmd={np.round(cmd[frame], 1).tolist()}",
                f"SO101={np.round(so101[frame], 1).tolist()}",
            )
            for line_index, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (8, 20 + line_index * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color if line_index == 0 else (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            if ordinal % print_every == 0:
                print(f"[dagger-replay] rendered frame {frame} ({ordinal + 1}/{stop - start})")
    finally:
        writer.release()
    print(f"[dagger-replay] offline video={output_path}")
    return output_path


def current_joint_pos(observation: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [*observation["q"], observation["gripper"]], dtype=np.float64
    )


def make_safety(args: argparse.Namespace) -> JointSafety:
    return JointSafety(
        max_joint_delta=float(args.max_joint_delta),
        max_gripper_delta=float(args.max_gripper_delta),
        gripper_min=float(args.gripper_min),
        gripper_max=float(args.gripper_max),
        joint_min=np.asarray(args.joint_min, dtype=np.float64),
        joint_max=np.asarray(args.joint_max, dtype=np.float64),
        joint_limit_margin=float(args.joint_limit_margin),
    )


def _hold_and_stop(
    source: LivePingtiSource,
    current: np.ndarray,
    *,
    enable_motors: bool,
    reason: str,
) -> None:
    if enable_motors:
        source.send(current)
    print(f"[dagger-replay] stopped with measured-pose hold: {reason}")


def _operator_stopped(command: Any) -> str | None:
    if not command.connected:
        return "keyboard_disconnected"
    if command.abort:
        return "abort_key"
    if command.hold:
        return "hold_key"
    return None


def move_to_start(
    *,
    args: argparse.Namespace,
    source: LivePingtiSource,
    keyboard: TerminalKeyboard,
    safety: JointSafety,
    target: np.ndarray,
    logger: JsonlLogger,
) -> bool:
    observation = source.observe()
    initial = current_joint_pos(observation)
    steps = max(1, int(round(args.move_to_start_s * args.replay_frequency)))
    print(
        f"[dagger-replay] moving to recorded start over {args.move_to_start_s:.1f}s; "
        "press H or Q to stop"
    )
    with RateLoop(
        frequency=args.replay_frequency,
        max_iterations=steps,
        verbose=args.verbose_rate,
    ) as loop:
        for step in loop:
            observation = source.observe()
            current = current_joint_pos(observation)
            command = keyboard.poll()
            stop_reason = _operator_stopped(command)
            if stop_reason is not None:
                _hold_and_stop(
                    source, current, enable_motors=True, reason=stop_reason
                )
                return False
            alpha = float(step + 1) / float(steps)
            desired = initial + alpha * (target - initial)
            safe, safety_debug = safety.clip(current, desired)
            sent = source.send(safe)
            logger.write(
                {
                    **step_record_base(-steps + step, False),
                    "event": "move_to_start",
                    "joint_pos": current.tolist(),
                    "desired_joint_pos": desired.tolist(),
                    "safe_joint_pos": safe.tolist(),
                    "safety": safety_debug,
                    "sent_action": sent,
                }
            )
    return True


def wait_for_replay_confirmation(
    *,
    args: argparse.Namespace,
    source: LivePingtiSource,
    keyboard: TerminalKeyboard,
    safety: JointSafety,
    target: np.ndarray,
) -> bool:
    print(
        "[dagger-replay] at recorded start. Check the scene is collision-free, "
        "then press Enter to begin replay; H/Q cancels."
    )
    period = 1.0 / args.replay_frequency
    while True:
        started = time.monotonic()
        observation = source.observe()
        current = current_joint_pos(observation)
        command = keyboard.poll()
        stop_reason = _operator_stopped(command)
        if stop_reason is not None:
            _hold_and_stop(source, current, enable_motors=True, reason=stop_reason)
            return False
        if command.confirm_takeover:
            return True
        safe, _ = safety.clip(current, target)
        source.send(safe)
        time.sleep(max(0.0, period - (time.monotonic() - started)))


def run_hardware_replay(
    episode: SO101DaggerEpisode,
    *,
    start: int,
    stop: int,
    args: argparse.Namespace,
) -> None:
    if args.enable_motors:
        if not sys.stdin.isatty():
            raise RuntimeError("Motor replay confirmation requires an interactive TTY")
        print(
            "[dagger-replay] MOTOR REPLAY will move PingTi using recorded commands. "
            "Remove task objects/branches unless intentionally reproducing the scene."
        )
        if input("Type REPLAY and press Enter to connect: ").strip() != "REPLAY":
            raise RuntimeError("Motor replay confirmation did not match REPLAY")

    source = LivePingtiSource(args)
    safety = make_safety(args)
    keyboard = TerminalKeyboard()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = Path(args.hardware_log_root).expanduser() / (
        f"pingti_dagger_replay_{episode.path.stem}_{stamp}.jsonl"
    )
    connected = False
    keyboard_connected = False
    try:
        source.connect(calibrate=args.calibrate)
        connected = True
        targets = np.asarray(
            episode.arrays[
                "cmd_joint_pos" if args.command_source == "action" else "obs_joint_pos"
            ],
            dtype=np.float64,
        )
        with JsonlLogger(log_path) as logger:
            logger.write(
                {
                    **step_record_base(-1, not args.enable_motors),
                    "event": "dagger_replay_start",
                    "episode_path": str(episode.path),
                    "selected_frames": [start, stop],
                    "command_source": args.command_source,
                    "timing": args.timing,
                    "replay_speed": float(args.replay_speed),
                    "enable_motors": bool(args.enable_motors),
                }
            )
            if args.enable_motors:
                keyboard.connect()
                keyboard_connected = True
                if not move_to_start(
                    args=args,
                    source=source,
                    keyboard=keyboard,
                    safety=safety,
                    target=np.asarray(episode.arrays["obs_joint_pos"][start]),
                    logger=logger,
                ):
                    return
                if not wait_for_replay_confirmation(
                    args=args,
                    source=source,
                    keyboard=keyboard,
                    safety=safety,
                    target=np.asarray(episode.arrays["obs_joint_pos"][start]),
                ):
                    return

            print(
                f"[dagger-replay] hardware {'REPLAY' if args.enable_motors else 'DRY-RUN'} "
                f"frames=[{start}, {stop}) timing={args.timing} "
                f"speed={args.replay_speed:g}x"
            )
            stopped = False
            recorded_timestamps = np.asarray(
                episode.arrays["timestamp_s"], dtype=np.float64
            ).reshape(-1)
            replay_started = time.monotonic()
            for ordinal, frame in enumerate(range(start, stop)):
                loop_start = time.perf_counter()
                observation = source.observe()
                current = current_joint_pos(observation)
                if keyboard_connected:
                    command = keyboard.poll()
                    stop_reason = _operator_stopped(command)
                    if stop_reason is not None:
                        _hold_and_stop(
                            source,
                            current,
                            enable_motors=args.enable_motors,
                            reason=stop_reason,
                        )
                        stopped = True
                        break
                target = targets[frame]
                safe, safety_debug = safety.clip(current, target)
                sent = (
                    {"dry_run": True}
                    if not args.enable_motors
                    else source.send(safe)
                )
                logger.write(
                    {
                        **step_record_base(ordinal, not args.enable_motors),
                        "frame_index": frame,
                        "control_mode": MODE_NAMES[int(episode.modes[frame])],
                        "intervention_mask": bool(episode.intervention_mask[frame]),
                        "joint_pos": current.tolist(),
                        "recorded_target": target.tolist(),
                        "safe_target": safe.tolist(),
                        "safety": safety_debug,
                        "sent_action": sent,
                        "loop_ms": (time.perf_counter() - loop_start) * 1000.0,
                    }
                )
                if ordinal % args.print_every == 0:
                    print(
                        f"[dagger-replay] step={ordinal:05d} frame={frame:06d} "
                        f"mode={MODE_NAMES[int(episode.modes[frame])]} "
                        f"q={np.round(current, 2).tolist()} "
                        f"target={np.round(target, 2).tolist()}"
                    )
                if frame + 1 < stop:
                    if args.timing == "recorded":
                        next_elapsed = (
                            recorded_timestamps[frame + 1]
                            - recorded_timestamps[start]
                        ) / args.replay_speed
                    else:
                        next_elapsed = (ordinal + 1) / (
                            args.replay_frequency * args.replay_speed
                        )
                    time.sleep(
                        max(0.0, replay_started + next_elapsed - time.monotonic())
                    )
            logger.write(
                {
                    **step_record_base(stop - start, not args.enable_motors),
                    "event": "dagger_replay_end",
                    "stopped_by_operator": stopped,
                }
            )
        print(f"[dagger-replay] hardware log={log_path}")
    finally:
        if keyboard_connected:
            keyboard.close()
        if connected:
            source.disconnect()


def default_video_path(episode: SO101DaggerEpisode, args: argparse.Namespace) -> Path:
    if args.output_video is not None:
        return Path(args.output_video).expanduser()
    suffix = "full" if args.scope == "full" else f"intervention_{args.intervention_index}"
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return Path("logs/pingti_hpt/dagger_replay_videos") / (
        f"{episode.path.stem}_{suffix}_{stamp}.mp4"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zarr-episode", required=True)
    parser.add_argument("--scope", choices=("full", "intervention"), default="intervention")
    parser.add_argument("--intervention-index", type=int, default=0)
    parser.add_argument("--context-before-s", type=float, default=1.0)
    parser.add_argument("--context-after-s", type=float, default=1.0)
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--allow-no-intervention", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--video-fps", type=float, default=None)
    parser.add_argument("--video-codec", default="mp4v")

    parser.add_argument("--hardware", action="store_true")
    parser.add_argument("--enable-motors", action="store_true")
    parser.add_argument("--command-source", choices=("action", "state"), default="action")
    parser.add_argument("--timing", choices=("recorded", "fixed"), default="recorded")
    parser.add_argument("--replay-speed", type=float, default=1.0)
    parser.add_argument("--replay-frequency", type=float, default=None)
    parser.add_argument("--move-to-start-s", type=float, default=10.0)
    parser.add_argument(
        "--robot-type",
        choices=("pingti_lite_follower", "pingti_follower"),
        default=DEFAULT_ROBOT_TYPE,
    )
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--robot-id", default=DEFAULT_ROBOT_ID)
    parser.add_argument("--calibration-dir", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--use-degrees", action="store_true")
    parser.add_argument(
        "--keep-torque-on-disconnect",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--lerobot-max-relative-target", type=float, default=None)
    parser.add_argument("--use-force-proxy", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--action-filter-type", choices=("none", "lowpass", "moving_average", "adaptive"), default="none")
    parser.add_argument("--action-filter-alpha", type=float, default=0.3)
    parser.add_argument("--action-filter-window-size", type=int, default=3)
    parser.add_argument("--action-filter-adaptation-threshold", type=float, default=0.1)
    parser.add_argument("--top-camera", default="0")
    parser.add_argument("--wrist-camera", default="2")
    parser.add_argument("--top-camera-key", default="observation.images.top")
    parser.add_argument("--wrist-camera-key", default="observation.images.right")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-fourcc", default=None)
    parser.add_argument("--top-rotate-180", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wrist-rotate-180", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-joint-delta", type=float, default=3.0)
    parser.add_argument("--max-gripper-delta", type=float, default=10.0)
    parser.add_argument("--gripper-min", type=float, default=0.0)
    parser.add_argument("--gripper-max", type=float, default=100.0)
    parser.add_argument("--joint-min", nargs=5, type=float, default=[-100.0] * 5)
    parser.add_argument("--joint-max", nargs=5, type=float, default=[100.0] * 5)
    parser.add_argument("--joint-limit-margin", type=float, default=2.0)
    parser.add_argument("--hardware-log-root", default="logs/pingti_hpt/dagger_replay_logs")
    parser.add_argument("--print-every", type=int, default=30)
    parser.add_argument("--verbose-rate", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.enable_motors and not args.hardware:
        raise ValueError("--enable-motors requires --hardware")
    for name in ("context_before_s", "context_after_s"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be non-negative")
    if args.video_fps is not None and args.video_fps <= 0:
        raise ValueError("--video-fps must be positive")
    if len(args.video_codec) != 4:
        raise ValueError("--video-codec must contain exactly four characters")
    if args.replay_frequency is not None and args.replay_frequency <= 0:
        raise ValueError("--replay-frequency must be positive")
    if args.replay_speed <= 0:
        raise ValueError("--replay-speed must be positive")
    if args.enable_motors and args.move_to_start_s <= 0:
        raise ValueError("--move-to-start-s must be positive")
    if args.max_joint_delta <= 0 or args.max_gripper_delta <= 0:
        raise ValueError("Replay delta limits must be positive")
    if args.print_every <= 0:
        raise ValueError("--print-every must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    episode = SO101DaggerEpisode(
        args.zarr_episode,
        require_intervention=not args.allow_no_intervention,
    )
    start, stop = episode.selected_range(
        scope=args.scope,
        intervention_index=args.intervention_index,
        context_before_s=args.context_before_s,
        context_after_s=args.context_after_s,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )
    args.replay_frequency = (
        episode.summary.fps
        if args.replay_frequency is None
        else float(args.replay_frequency)
    )
    print_summary(episode, start, stop)
    if not args.no_video:
        render_offline_video(
            episode,
            start=start,
            stop=stop,
            output_path=default_video_path(episode, args),
            fps=episode.summary.fps if args.video_fps is None else args.video_fps,
            codec=args.video_codec,
            print_every=args.print_every,
        )
    if args.hardware:
        run_hardware_replay(episode, start=start, stop=stop, args=args)


if __name__ == "__main__":
    main()
