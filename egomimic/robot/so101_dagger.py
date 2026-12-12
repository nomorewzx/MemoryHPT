"""SO101 temporary-leader arbitration for PingTi DAgger rollouts.

The SO101 is normally a follower arm.  This module deliberately uses its
existing follower calibration while treating it as a readable leader during
human intervention. A terminal keyboard selects takeover/hold/policy/abort;
the SO101 supplies the six linked joint targets.
"""

from __future__ import annotations

import os
import select
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
WRIST_ROLL_INDEX = 4
DEFAULT_ALIGNMENT_SPEED = np.asarray(
    [5.3, 15.8, 13.2, 15.8, 10.5, 5.0], dtype=np.float64
)
DEFAULT_ALIGNMENT_TOLERANCE = np.asarray(
    [2.5, 2.5, 3.5, 3.0, 4.0, 4.0], dtype=np.float64
)


class SO101DaggerMode(str, Enum):
    POLICY = "policy"
    ALIGNING = "aligning"
    READY = "ready"
    TAKEOVER = "takeover"
    HOLD = "hold"


@dataclass(frozen=True)
class SO101OperatorCommand:
    takeover: bool = False
    confirm_takeover: bool = False
    hold: bool = False
    resume: bool = False
    abort: bool = False
    connected: bool = True
    key_events: tuple[str, ...] = ()
    timestamp: float = 0.0


class TerminalKeyboard:
    """Non-blocking single-key reader for an interactive POSIX terminal.

    A regular terminal does not report key-up events, so alignment is requested
    by ``T``/Space, takeover requires a distinct ``Enter`` confirmation, and
    the session is explicitly released by ``H``. Terminal settings are always
    restored by :meth:`close`.
    """

    def __init__(self, stream: Any | None = None):
        self.stream = sys.stdin if stream is None else stream
        self.fd: int | None = None
        self._saved_attributes: Any | None = None
        self._takeover_latched = False
        self.connected = False

    def connect(self) -> None:
        if os.name != "posix":
            raise RuntimeError("SO101 keyboard control currently requires POSIX")
        if not self.stream.isatty():
            raise RuntimeError(
                "SO101 DAgger keyboard control requires an interactive terminal (TTY)"
            )
        import termios
        import tty

        self.fd = self.stream.fileno()
        self._saved_attributes = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.connected = True

    def close(self) -> None:
        if self.fd is not None and self._saved_attributes is not None:
            import termios

            try:
                termios.tcsetattr(
                    self.fd, termios.TCSADRAIN, self._saved_attributes
                )
            except termios.error:
                pass
        self.fd = None
        self._saved_attributes = None
        self.connected = False

    def poll(self) -> SO101OperatorCommand:
        if not self.connected or self.fd is None:
            return SO101OperatorCommand(connected=False, timestamp=time.monotonic())

        keys: list[str] = []
        try:
            while select.select([self.fd], [], [], 0.0)[0]:
                chunk = os.read(self.fd, 64)
                if not chunk:
                    self.connected = False
                    break
                keys.extend(chunk.decode("utf-8", errors="ignore"))
        except OSError:
            self.connected = False

        hold = False
        resume = False
        abort = False
        confirm_takeover = False
        named_events: list[str] = []
        for key in keys:
            lowered = key.lower()
            if lowered == "t" or key == " ":
                self._takeover_latched = True
                named_events.append("takeover_key")
            elif key in ("\r", "\n"):
                confirm_takeover = True
                named_events.append("confirm_takeover_key")
            elif lowered == "h":
                self._takeover_latched = False
                hold = True
                named_events.append("hold_key")
            elif lowered == "p":
                resume = True
                named_events.append("policy_key")
            elif lowered == "q":
                self._takeover_latched = False
                abort = True
                named_events.append("abort_key")

        return SO101OperatorCommand(
            takeover=self._takeover_latched,
            confirm_takeover=confirm_takeover,
            hold=hold,
            resume=resume,
            abort=abort,
            connected=self.connected,
            key_events=tuple(named_events),
            timestamp=time.monotonic(),
        )


@dataclass(frozen=True)
class SO101DaggerDecision:
    mode: SO101DaggerMode
    target: np.ndarray | None
    so101_target: np.ndarray
    so101_torque_enabled: bool
    event: str | None
    invalidate_policy: bool
    force_policy_query: bool
    stop_rollout: bool
    alignment_goal: np.ndarray | None
    alignment_error: np.ndarray | None
    alignment_elapsed_s: float | None
    pingti_anchor: np.ndarray | None
    so101_anchor: np.ndarray | None
    human_delta: np.ndarray | None


def _vector(name: str, value: np.ndarray, *, positive: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (6,) or np.any(~np.isfinite(result)):
        raise ValueError(f"{name} must contain six finite values")
    if positive and np.any(result <= 0):
        raise ValueError(f"{name} must contain six positive values")
    return result


def _wrapped_delta(target: np.ndarray, source: np.ndarray, *, period: float) -> np.ndarray:
    delta = np.asarray(target, dtype=np.float64) - np.asarray(source, dtype=np.float64)
    delta = delta.copy()
    half_period = period / 2.0
    delta[WRIST_ROLL_INDEX] = (
        (delta[WRIST_ROLL_INDEX] + half_period) % period
    ) - half_period
    return delta


class SO101DaggerController:
    """Freeze PingTi, align SO101, then map SO101 motion as anchored deltas."""

    def __init__(
        self,
        *,
        alignment_speed: np.ndarray = DEFAULT_ALIGNMENT_SPEED,
        alignment_tolerance: np.ndarray = DEFAULT_ALIGNMENT_TOLERANCE,
        delta_scale: np.ndarray | None = None,
        alignment_stable_steps: int = 5,
        alignment_timeout_s: float = 30.0,
        nominal_frequency: float = 30.0,
        max_dt: float = 0.1,
        use_degrees: bool = False,
        start_mode: SO101DaggerMode = SO101DaggerMode.HOLD,
        align_only: bool = False,
        alignment_min: np.ndarray | None = None,
        alignment_max: np.ndarray | None = None,
    ):
        self.alignment_speed = _vector(
            "alignment_speed", alignment_speed, positive=True
        )
        self.alignment_tolerance = _vector(
            "alignment_tolerance", alignment_tolerance, positive=True
        )
        self.delta_scale = _vector(
            "delta_scale",
            np.ones(6, dtype=np.float64) if delta_scale is None else delta_scale,
        )
        if np.any(self.delta_scale == 0):
            raise ValueError("delta_scale values cannot be zero")
        if alignment_stable_steps <= 0:
            raise ValueError("alignment_stable_steps must be positive")
        if alignment_timeout_s <= 0:
            raise ValueError("alignment_timeout_s must be positive")
        if nominal_frequency <= 0 or max_dt <= 0:
            raise ValueError("nominal_frequency and max_dt must be positive")
        if (alignment_min is None) != (alignment_max is None):
            raise ValueError("alignment_min and alignment_max must be supplied together")
        self.alignment_min = (
            None if alignment_min is None else _vector("alignment_min", alignment_min)
        )
        self.alignment_max = (
            None if alignment_max is None else _vector("alignment_max", alignment_max)
        )
        if self.alignment_min is not None and np.any(
            self.alignment_min >= self.alignment_max
        ):
            raise ValueError("Each alignment_min must be less than alignment_max")

        self.mode = SO101DaggerMode(start_mode)
        if self.mode not in (SO101DaggerMode.HOLD, SO101DaggerMode.POLICY):
            raise ValueError("SO101 DAgger can start only in hold or policy mode")
        self.alignment_stable_steps = int(alignment_stable_steps)
        self.alignment_timeout_s = float(alignment_timeout_s)
        self.nominal_dt = 1.0 / float(nominal_frequency)
        self.max_dt = float(max_dt)
        self.wrist_period = 360.0 if use_degrees else 200.0
        self.align_only = bool(align_only)

        self._last_update: float | None = None
        self._resume_was_pressed = False
        self._abort_was_pressed = False
        self._alignment_started_at: float | None = None
        self._alignment_stable_count = 0
        self._pingti_hold: np.ndarray | None = None
        self._so101_hold: np.ndarray | None = None
        self._alignment_goal: np.ndarray | None = None
        self._alignment_command: np.ndarray | None = None
        self._pingti_anchor: np.ndarray | None = None
        self._so101_anchor: np.ndarray | None = None
        self._takeover_rearm_required = False

    def _clip_alignment_goal(self, goal: np.ndarray) -> np.ndarray:
        if self.alignment_min is None or self.alignment_max is None:
            return goal.copy()
        return np.clip(goal, self.alignment_min, self.alignment_max)

    def _enter_hold(
        self, current_pingti: np.ndarray, current_so101: np.ndarray
    ) -> None:
        self.mode = SO101DaggerMode.HOLD
        self._pingti_hold = current_pingti.copy()
        self._so101_hold = current_so101.copy()
        self._alignment_started_at = None
        self._alignment_stable_count = 0
        self._alignment_goal = None
        self._alignment_command = None
        self._pingti_anchor = None
        self._so101_anchor = None

    def _begin_alignment(
        self, current_pingti: np.ndarray, current_so101: np.ndarray, now: float
    ) -> None:
        self.mode = SO101DaggerMode.ALIGNING
        self._pingti_hold = current_pingti.copy()
        self._so101_hold = current_so101.copy()
        # Both arms were calibrated against the same SO100 leader.  Identity is
        # therefore the correct alignment in normalized joint space.  Manual
        # motion is mapped from fresh anchors after alignment, so fixed
        # calibration offsets cannot create a takeover jump.
        self._alignment_goal = self._clip_alignment_goal(current_pingti)
        self._alignment_command = self._clip_alignment_goal(current_so101)
        self._alignment_started_at = now
        self._alignment_stable_count = 0
        self._pingti_anchor = None
        self._so101_anchor = None

    def fail_safe(
        self,
        current_pingti: np.ndarray,
        current_so101: np.ndarray,
        *,
        reason: str,
    ) -> SO101DaggerDecision:
        current_pingti = _vector("current_pingti", current_pingti)
        current_so101 = _vector("current_so101", current_so101)
        self._enter_hold(current_pingti, current_so101)
        return self._decision(
            target=self._pingti_hold,
            so101_target=self._so101_hold,
            torque_enabled=True,
            event=reason,
            invalidate_policy=True,
            stop_rollout=True,
        )

    def update(
        self,
        command: SO101OperatorCommand,
        current_pingti: np.ndarray,
        current_so101: np.ndarray,
        *,
        now: float,
    ) -> SO101DaggerDecision:
        current_pingti = _vector("current_pingti", current_pingti)
        current_so101 = _vector("current_so101", current_so101)
        now = float(now)
        if self._last_update is None:
            dt = self.nominal_dt
        else:
            dt = float(np.clip(now - self._last_update, 0.0, self.max_dt))
        self._last_update = now

        resume_edge = command.resume and not self._resume_was_pressed
        abort_edge = command.abort and not self._abort_was_pressed
        self._resume_was_pressed = command.resume
        self._abort_was_pressed = command.abort

        if self._so101_hold is None:
            self._so101_hold = current_so101.copy()
        if self.mode is SO101DaggerMode.HOLD and self._pingti_hold is None:
            self._pingti_hold = current_pingti.copy()

        if not command.connected:
            return self.fail_safe(
                current_pingti, current_so101, reason="keyboard_disconnected"
            )
        if abort_edge:
            return self.fail_safe(current_pingti, current_so101, reason="abort")

        event: str | None = None
        invalidate_policy = False
        force_policy_query = False
        stop_rollout = False
        alignment_error: np.ndarray | None = None
        alignment_elapsed_s: float | None = None
        human_delta: np.ndarray | None = None

        if command.hold and self.mode is not SO101DaggerMode.HOLD:
            previous_mode = self.mode
            self._enter_hold(current_pingti, current_so101)
            if previous_mode is SO101DaggerMode.TAKEOVER:
                event = "takeover_end_hold"
            elif previous_mode is SO101DaggerMode.ALIGNING:
                event = "so101_alignment_cancelled_hold"
            elif previous_mode is SO101DaggerMode.READY:
                event = "so101_ready_cancelled_hold"
            else:
                event = "operator_hold"
            invalidate_policy = True

        elif self.mode is SO101DaggerMode.POLICY:
            if command.takeover:
                self._begin_alignment(current_pingti, current_so101, now)
                event = "so101_alignment_start"
                invalidate_policy = True

        elif self.mode is SO101DaggerMode.HOLD:
            if not command.takeover:
                self._takeover_rearm_required = False
            if command.takeover and not self._takeover_rearm_required:
                self._begin_alignment(current_pingti, current_so101, now)
                event = "so101_alignment_start"
                invalidate_policy = True
            elif resume_edge:
                self.mode = SO101DaggerMode.POLICY
                self._pingti_hold = None
                event = "policy_resume"
                invalidate_policy = True
                force_policy_query = True

        elif self.mode is SO101DaggerMode.ALIGNING:
            if not command.takeover:
                self._enter_hold(current_pingti, current_so101)
                event = "so101_alignment_cancelled_hold"
                invalidate_policy = True

        elif self.mode is SO101DaggerMode.READY:
            if not command.takeover:
                self._enter_hold(current_pingti, current_so101)
                event = "so101_ready_cancelled_hold"
                invalidate_policy = True
            elif command.confirm_takeover:
                self.mode = SO101DaggerMode.TAKEOVER
                self._pingti_anchor = current_pingti.copy()
                self._so101_anchor = current_so101.copy()
                event = "takeover_start"
                invalidate_policy = True

        elif self.mode is SO101DaggerMode.TAKEOVER and not command.takeover:
            self._enter_hold(current_pingti, current_so101)
            event = "takeover_end_hold"
            invalidate_policy = True

        if self.mode is SO101DaggerMode.ALIGNING:
            assert self._alignment_goal is not None
            assert self._alignment_command is not None
            assert self._alignment_started_at is not None
            alignment_error = _wrapped_delta(
                self._alignment_goal, current_so101, period=self.wrist_period
            )
            alignment_elapsed_s = max(0.0, now - self._alignment_started_at)
            if np.all(np.abs(alignment_error) <= self.alignment_tolerance):
                self._alignment_stable_count += 1
            else:
                self._alignment_stable_count = 0

            if self._alignment_stable_count >= self.alignment_stable_steps:
                if self.align_only:
                    self._enter_hold(current_pingti, current_so101)
                    self._takeover_rearm_required = True
                    return self._decision(
                        target=self._pingti_hold,
                        so101_target=self._so101_hold,
                        torque_enabled=True,
                        event="so101_alignment_complete_hold",
                        invalidate_policy=True,
                        force_policy_query=False,
                        stop_rollout=False,
                        alignment_error=alignment_error,
                        alignment_elapsed_s=alignment_elapsed_s,
                    )
                self.mode = SO101DaggerMode.READY
                self._pingti_hold = current_pingti.copy()
                self._so101_hold = current_so101.copy()
                self._alignment_started_at = None
                self._alignment_stable_count = 0
                return self._decision(
                    target=self._pingti_hold,
                    so101_target=self._so101_hold,
                    torque_enabled=True,
                    event="so101_alignment_ready",
                    invalidate_policy=True,
                    force_policy_query=False,
                    stop_rollout=False,
                    alignment_error=alignment_error,
                    alignment_elapsed_s=alignment_elapsed_s,
                )

            if alignment_elapsed_s >= self.alignment_timeout_s:
                self._enter_hold(current_pingti, current_so101)
                return self._decision(
                    target=self._pingti_hold,
                    so101_target=self._so101_hold,
                    torque_enabled=True,
                    event="so101_alignment_timeout",
                    invalidate_policy=True,
                    stop_rollout=True,
                    alignment_error=alignment_error,
                    alignment_elapsed_s=alignment_elapsed_s,
                )

            command_error = _wrapped_delta(
                self._alignment_goal,
                self._alignment_command,
                period=self.wrist_period,
            )
            step = np.clip(
                command_error,
                -self.alignment_speed * dt,
                self.alignment_speed * dt,
            )
            so101_target = self._clip_alignment_goal(
                self._alignment_command + step
            )
            self._alignment_command = so101_target.copy()
            assert self._pingti_hold is not None
            return self._decision(
                target=self._pingti_hold,
                so101_target=so101_target,
                torque_enabled=True,
                event=event,
                invalidate_policy=invalidate_policy,
                force_policy_query=False,
                stop_rollout=False,
                alignment_error=alignment_error,
                alignment_elapsed_s=alignment_elapsed_s,
            )

        if self.mode is SO101DaggerMode.TAKEOVER:
            assert self._pingti_anchor is not None and self._so101_anchor is not None
            human_delta = _wrapped_delta(
                current_so101, self._so101_anchor, period=self.wrist_period
            )
            target = self._pingti_anchor + self.delta_scale * human_delta
            return self._decision(
                target=target,
                so101_target=current_so101,
                torque_enabled=False,
                event=event,
                invalidate_policy=invalidate_policy,
                force_policy_query=force_policy_query,
                stop_rollout=stop_rollout,
                human_delta=human_delta,
            )

        if self.mode is SO101DaggerMode.READY:
            assert self._pingti_hold is not None and self._so101_hold is not None
            return self._decision(
                target=self._pingti_hold,
                so101_target=self._so101_hold,
                torque_enabled=True,
                event=event,
                invalidate_policy=invalidate_policy,
                force_policy_query=force_policy_query,
                stop_rollout=stop_rollout,
            )

        if self.mode is SO101DaggerMode.POLICY:
            assert self._so101_hold is not None
            return self._decision(
                target=None,
                so101_target=self._so101_hold,
                torque_enabled=True,
                event=event,
                invalidate_policy=invalidate_policy,
                force_policy_query=force_policy_query,
                stop_rollout=stop_rollout,
            )

        assert self.mode is SO101DaggerMode.HOLD
        assert self._pingti_hold is not None and self._so101_hold is not None
        return self._decision(
            target=self._pingti_hold,
            so101_target=self._so101_hold,
            torque_enabled=True,
            event=event,
            invalidate_policy=invalidate_policy,
            force_policy_query=force_policy_query,
            stop_rollout=stop_rollout,
        )

    def _decision(
        self,
        *,
        target: np.ndarray | None,
        so101_target: np.ndarray,
        torque_enabled: bool,
        event: str | None,
        invalidate_policy: bool,
        force_policy_query: bool = False,
        stop_rollout: bool = False,
        alignment_error: np.ndarray | None = None,
        alignment_elapsed_s: float | None = None,
        human_delta: np.ndarray | None = None,
    ) -> SO101DaggerDecision:
        return SO101DaggerDecision(
            mode=self.mode,
            target=None if target is None else target.copy(),
            so101_target=so101_target.copy(),
            so101_torque_enabled=bool(torque_enabled),
            event=event,
            invalidate_policy=bool(invalidate_policy),
            force_policy_query=bool(force_policy_query),
            stop_rollout=bool(stop_rollout),
            alignment_goal=(
                None if self._alignment_goal is None else self._alignment_goal.copy()
            ),
            alignment_error=(
                None if alignment_error is None else alignment_error.copy()
            ),
            alignment_elapsed_s=alignment_elapsed_s,
            pingti_anchor=(
                None if self._pingti_anchor is None else self._pingti_anchor.copy()
            ),
            so101_anchor=(
                None if self._so101_anchor is None else self._so101_anchor.copy()
            ),
            human_delta=None if human_delta is None else human_delta.copy(),
        )


def resolve_calibration(
    calibration_file: str | Path, robot_id: str | None
) -> tuple[Path, str]:
    path = Path(calibration_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    resolved_id = path.stem if robot_id is None else robot_id
    if resolved_id != path.stem:
        raise ValueError(
            f"SO101 robot id {resolved_id!r} must match calibration filename stem "
            f"{path.stem!r}"
        )
    return path, resolved_id


class SO101TemporaryLeader:
    """Read an SO101 follower as a leader and safely switch its motor torque."""

    def __init__(
        self,
        *,
        port: str,
        calibration_file: str | Path,
        robot_id: str | None,
        use_degrees: bool,
        command_enabled: bool,
        keep_torque_on_disconnect: bool = True,
        limit_margin: float = 2.0,
    ):
        if limit_margin < 0:
            raise ValueError("limit_margin must be non-negative")
        self.port = port
        self.calibration_file, self.robot_id = resolve_calibration(
            calibration_file, robot_id
        )
        self.use_degrees = bool(use_degrees)
        self.command_enabled = bool(command_enabled)
        self.keep_torque_on_disconnect = bool(keep_torque_on_disconnect)
        self.limit_margin = float(limit_margin)
        self.leader: Any | None = None
        self.connected = False
        self.torque_enabled = False
        self.last_position: np.ndarray | None = None
        self.last_goal: np.ndarray | None = None
        self.operating_modes: dict[str, int] = {}

    @property
    def bus(self):
        if self.leader is None:
            raise RuntimeError("SO101 is not initialized")
        return self.leader.bus

    def connect(self) -> np.ndarray:
        from lerobot.motors.feetech import OperatingMode
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        config = SO101LeaderConfig(
            port=self.port,
            id=self.robot_id,
            calibration_dir=self.calibration_file.parent,
            use_degrees=self.use_degrees,
        )
        leader = SO101Leader(config)
        if leader.calibration_fpath.resolve() != self.calibration_file:
            raise RuntimeError(
                f"Resolved LeRobot calibration {leader.calibration_fpath} does not "
                f"match requested file {self.calibration_file}"
            )
        self.leader = leader
        try:
            # Avoid SOLeader.connect(): it writes persistent motor configuration.
            # This arm is already a calibrated follower and only needs a checked
            # position-mode bus, torque switching, reads, and goal writes.
            self.bus.connect()
            self.connected = True
            self.bus.disable_torque()
            self.torque_enabled = False
            if not leader.is_calibrated:
                raise RuntimeError(
                    "SO101 calibration does not match the selected file. Automatic "
                    "calibration is disabled for DAgger."
                )
            modes = self.bus.sync_read("Operating_Mode", normalize=False)
            self.operating_modes = {name: int(value) for name, value in modes.items()}
            wrong = {
                name: value
                for name, value in self.operating_modes.items()
                if value != OperatingMode.POSITION.value
            }
            if wrong:
                raise RuntimeError(
                    "SO101 motors must already be in position mode; refusing to change "
                    f"persistent configuration automatically. Wrong modes: {wrong}"
                )
            current = self.read()
            if self.command_enabled:
                self.apply(current, torque_enabled=True)
            return current
        except Exception:
            self.disconnect(force_disable=True)
            raise

    def read(self) -> np.ndarray:
        if not self.connected or self.leader is None:
            raise RuntimeError("SO101 is not connected")
        action = self.leader.get_action()
        current = np.asarray(
            [float(action[f"{name}.pos"]) for name in JOINT_NAMES],
            dtype=np.float64,
        )
        if current.shape != (6,) or np.any(~np.isfinite(current)):
            raise RuntimeError(f"Invalid SO101 position sample: {current}")
        self.last_position = current.copy()
        return current

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        low = np.empty(6, dtype=np.float64)
        high = np.empty(6, dtype=np.float64)
        if not self.use_degrees:
            low[:5] = -100.0 + self.limit_margin
            high[:5] = 100.0 - self.limit_margin
        else:
            for index, name in enumerate(JOINT_NAMES[:5]):
                calibration = self.bus.calibration[name]
                motor = self.bus.motors[name]
                resolution = self.bus.model_resolution_table[motor.model] - 1
                midpoint = (calibration.range_min + calibration.range_max) / 2.0
                low[index] = (
                    (calibration.range_min - midpoint) * 360.0 / resolution
                    + self.limit_margin
                )
                high[index] = (
                    (calibration.range_max - midpoint) * 360.0 / resolution
                    - self.limit_margin
                )
        low[5] = 0.0 + self.limit_margin
        high[5] = 100.0 - self.limit_margin
        if np.any(low >= high):
            raise RuntimeError(
                f"SO101 limit margin {self.limit_margin} leaves an empty range"
            )
        return low, high

    def clip_goal(self, target: np.ndarray) -> np.ndarray:
        target = _vector("SO101 target", target)
        low, high = self.limits()
        return np.clip(target, low, high)

    def apply(
        self, target: np.ndarray, *, torque_enabled: bool
    ) -> dict[str, Any]:
        if not self.connected:
            raise RuntimeError("SO101 is not connected")
        safe_target = self.clip_goal(target)
        clipped = bool(np.any(np.abs(safe_target - target) > 1e-6))
        self.last_goal = safe_target.copy()
        if not self.command_enabled:
            return {
                "dry_run": True,
                "goal": safe_target.tolist(),
                "goal_clipped": clipped,
                "torque_enabled": False,
            }

        values = {
            name: float(safe_target[index])
            for index, name in enumerate(JOINT_NAMES)
        }
        if torque_enabled:
            # Always install the current/rate-limited goal before enabling
            # torque. This prevents the servo from jumping to a stale goal.
            self.bus.sync_write("Goal_Position", values)
            if not self.torque_enabled:
                self.bus.enable_torque()
            self.torque_enabled = True
        elif self.torque_enabled:
            self.bus.disable_torque()
            self.torque_enabled = False
        return {
            "dry_run": False,
            "goal": safe_target.tolist(),
            "goal_clipped": clipped,
            "torque_enabled": self.torque_enabled,
        }

    def disconnect(self, *, force_disable: bool = False) -> None:
        if not self.connected or self.leader is None:
            return
        try:
            keep = (
                self.command_enabled
                and self.keep_torque_on_disconnect
                and not force_disable
            )
            if keep:
                try:
                    current = self.read()
                    self.apply(current, torque_enabled=True)
                except Exception:
                    keep = False
            self.bus.disconnect(disable_torque=not keep)
            self.torque_enabled = bool(keep)
        finally:
            self.connected = False


class AtomicDaggerEpisodeRecorder:
    """Incrementally write one train-compatible episode without overwriting data."""

    def __init__(
        self,
        final_path: str | Path,
        *,
        fps: int,
        task_name: str,
        task_description: str,
        metadata: dict[str, Any],
    ):
        self.final_path = Path(final_path).expanduser()
        self.temporary_path = self.final_path.with_name(
            f"{self.final_path.name}.inprogress-{os.getpid()}"
        )
        self.fps = int(fps)
        self.task_name = task_name
        self.task_description = task_description
        self.metadata = dict(metadata)
        self._handle: Any | None = None
        self.frames_written = 0

    def __enter__(self) -> "AtomicDaggerEpisodeRecorder":
        from egomimic.rldb.zarr.zarr_writer import ZarrWriter

        if self.final_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing DAgger episode {self.final_path}"
            )
        if self.temporary_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite incomplete DAgger episode {self.temporary_path}"
            )
        writer = ZarrWriter(
            episode_path=self.temporary_path,
            embodiment="so100_singlearm",
            fps=self.fps,
            task_name=self.task_name,
            task_description=self.task_description,
        )
        # Empty annotation arrays are not useful here, and some Zarr v3
        # backends reject a zero-sized shard. Intervention labels are numeric.
        writer.annotations = None
        self._handle = writer.write_incremental(metadata_override=self.metadata)
        self._handle.__enter__()
        return self

    def add_frame(
        self,
        *,
        images: dict[str, np.ndarray],
        numeric: dict[str, np.ndarray],
    ) -> None:
        if self._handle is None:
            raise RuntimeError("DAgger episode recorder is not open")
        self._handle.add_frame(images=images, numeric=numeric)
        self.frames_written += 1

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._handle is None:
            return False
        completed = exc_type is None
        result = self._handle.__exit__(exc_type, exc_value, traceback)
        if completed:
            self.final_path.parent.mkdir(parents=True, exist_ok=True)
            self.temporary_path.rename(self.final_path)
        return bool(result)
