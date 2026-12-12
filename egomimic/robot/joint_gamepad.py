"""Joint-space gamepad input and freeze-and-correct control arbitration.

The pygame dependency is imported lazily so pure state-machine tests and
non-gamepad rollouts do not require SDL.  Raw controller indices live in a
JSON mapping because SDL/XInput/DInput may expose the same controller with
different axis and button numbers.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np

# Median absolute leader-arm command velocity on active frames (>=1 joint
# unit/s), measured across the 404-episode, 581,148-frame PingTi apricot
# dataset. Full stick + full RT reaches these caps; RT released uses 25%.
DEFAULT_TELEOP_JOINT_SPEED = (5.3, 15.8, 13.2, 15.8, 10.5)
DEFAULT_TELEOP_GRIPPER_SPEED = 5.0


class GamepadMappingError(ValueError):
    """Raised when a mapping does not match the connected controller."""


@dataclass(frozen=True)
class RawGamepadState:
    axes: tuple[float, ...]
    buttons: tuple[bool, ...]
    connected: bool = True
    timestamp: float = 0.0
    name: str = ""


@dataclass(frozen=True)
class AxisBinding:
    index: int
    sign: float = 1.0

    def __post_init__(self) -> None:
        if self.index < 0:
            raise GamepadMappingError("Axis index must be non-negative")
        if self.sign == 0:
            raise GamepadMappingError("Axis sign cannot be zero")


@dataclass(frozen=True)
class ControlBinding:
    """A button or trigger-like axis normalized to [0, 1]."""

    kind: Literal["axis", "button"]
    index: int
    rest: float = 0.0
    active: float = 1.0
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in ("axis", "button"):
            raise GamepadMappingError(f"Unsupported control kind {self.kind!r}")
        if self.index < 0:
            raise GamepadMappingError("Control index must be non-negative")
        if not 0.0 <= self.threshold <= 1.0:
            raise GamepadMappingError("Control threshold must be in [0, 1]")
        if self.kind == "axis" and abs(self.active - self.rest) < 1e-6:
            raise GamepadMappingError("Axis control rest and active values must differ")

    def value(self, state: RawGamepadState) -> float:
        if self.kind == "button":
            if self.index >= len(state.buttons):
                raise GamepadMappingError(
                    f"Button {self.index} is absent; controller exposes {len(state.buttons)} buttons"
                )
            return float(state.buttons[self.index])
        if self.index >= len(state.axes):
            raise GamepadMappingError(
                f"Axis {self.index} is absent; controller exposes {len(state.axes)} axes"
            )
        normalized = (float(state.axes[self.index]) - self.rest) / (self.active - self.rest)
        return float(np.clip(normalized, 0.0, 1.0))

    def pressed(self, state: RawGamepadState) -> bool:
        return self.value(state) >= self.threshold


@dataclass(frozen=True)
class GamepadMapping:
    """Raw controller mapping for four stick axes and discrete controls."""

    joint_axes: tuple[AxisBinding, AxisBinding, AxisBinding, AxisBinding]
    deadman: ControlBinding
    speed: ControlBinding | None
    joint_5_negative_button: int
    joint_5_positive_button: int
    gripper_close_button: int
    gripper_open_button: int
    resume_button: int
    abort_button: int
    deadzone: float = 0.12
    curve: float = 2.0
    minimum_speed_scale: float = 0.25
    gripper_close_sign: float = 1.0

    def __post_init__(self) -> None:
        if len(self.joint_axes) != 4:
            raise GamepadMappingError("Exactly four joint stick axes are required")
        if not 0.0 <= self.deadzone < 1.0:
            raise GamepadMappingError("Deadzone must be in [0, 1)")
        if self.curve <= 0:
            raise GamepadMappingError("Curve must be positive")
        if not 0.0 <= self.minimum_speed_scale <= 1.0:
            raise GamepadMappingError("minimum_speed_scale must be in [0, 1]")
        for name in (
            "joint_5_negative_button",
            "joint_5_positive_button",
            "gripper_close_button",
            "gripper_open_button",
            "resume_button",
            "abort_button",
        ):
            if getattr(self, name) < 0:
                raise GamepadMappingError(f"{name} must be non-negative")
        if self.gripper_close_sign == 0:
            raise GamepadMappingError("gripper_close_sign cannot be zero")

    @classmethod
    def default_8bitdo_ultimate_2c_xinput(cls) -> "GamepadMapping":
        """Conventional SDL XInput mapping; verify it with the calibration tool."""
        return cls(
            # LX right, LY up, RY up, RX right become positive semantic inputs.
            joint_axes=(
                AxisBinding(0, 1.0),
                AxisBinding(1, -1.0),
                AxisBinding(4, -1.0),
                AxisBinding(3, 1.0),
            ),
            deadman=ControlBinding("axis", 2, rest=-1.0, active=1.0),
            speed=ControlBinding("axis", 5, rest=-1.0, active=1.0),
            joint_5_negative_button=4,
            joint_5_positive_button=5,
            gripper_close_button=0,
            gripper_open_button=1,
            resume_button=7,
            abort_button=6,
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GamepadMapping":
        try:
            joint_axes = tuple(AxisBinding(**item) for item in payload["joint_axes"])
            deadman = ControlBinding(**payload["deadman"])
            speed_payload = payload.get("speed")
            speed = None if speed_payload is None else ControlBinding(**speed_payload)
            return cls(
                joint_axes=joint_axes,  # type: ignore[arg-type]
                deadman=deadman,
                speed=speed,
                joint_5_negative_button=int(payload["joint_5_negative_button"]),
                joint_5_positive_button=int(payload["joint_5_positive_button"]),
                gripper_close_button=int(payload["gripper_close_button"]),
                gripper_open_button=int(payload["gripper_open_button"]),
                resume_button=int(payload["resume_button"]),
                abort_button=int(payload["abort_button"]),
                deadzone=float(payload.get("deadzone", 0.12)),
                curve=float(payload.get("curve", 2.0)),
                minimum_speed_scale=float(payload.get("minimum_speed_scale", 0.25)),
                gripper_close_sign=float(payload.get("gripper_close_sign", 1.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GamepadMappingError(f"Invalid gamepad mapping: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> "GamepadMapping":
        path = Path(path).expanduser()
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise GamepadMappingError(f"Expected JSON object in {path}")
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")
        return path


@dataclass(frozen=True)
class JointGamepadCommand:
    joint_velocity: np.ndarray
    gripper_velocity: float
    deadman: bool
    resume: bool
    abort: bool
    speed_scale: float
    connected: bool
    raw_state: RawGamepadState


def _button(state: RawGamepadState, index: int) -> bool:
    if index >= len(state.buttons):
        raise GamepadMappingError(
            f"Button {index} is absent; controller exposes {len(state.buttons)} buttons"
        )
    return bool(state.buttons[index])


def _shaped_axis(value: float, *, deadzone: float, curve: float) -> float:
    value = float(np.clip(value, -1.0, 1.0))
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    normalized = (magnitude - deadzone) / (1.0 - deadzone)
    return float(np.copysign(normalized**curve, value))


class GamepadMapper:
    def __init__(self, mapping: GamepadMapping):
        self.mapping = mapping

    def map(self, state: RawGamepadState) -> JointGamepadCommand:
        if not state.connected:
            return JointGamepadCommand(
                joint_velocity=np.zeros(5, dtype=np.float64),
                gripper_velocity=0.0,
                deadman=False,
                resume=False,
                abort=False,
                speed_scale=0.0,
                connected=False,
                raw_state=state,
            )

        joint_velocity = np.zeros(5, dtype=np.float64)
        for joint_index, binding in enumerate(self.mapping.joint_axes):
            if binding.index >= len(state.axes):
                raise GamepadMappingError(
                    f"Axis {binding.index} is absent; controller exposes {len(state.axes)} axes"
                )
            raw = float(state.axes[binding.index]) * binding.sign
            joint_velocity[joint_index] = _shaped_axis(
                raw,
                deadzone=self.mapping.deadzone,
                curve=self.mapping.curve,
            )

        joint_velocity[4] = float(
            _button(state, self.mapping.joint_5_positive_button)
            - _button(state, self.mapping.joint_5_negative_button)
        )
        gripper_velocity = self.mapping.gripper_close_sign * float(
            _button(state, self.mapping.gripper_close_button)
            - _button(state, self.mapping.gripper_open_button)
        )
        speed_input = 1.0 if self.mapping.speed is None else self.mapping.speed.value(state)
        speed_scale = self.mapping.minimum_speed_scale + (
            1.0 - self.mapping.minimum_speed_scale
        ) * speed_input
        return JointGamepadCommand(
            joint_velocity=joint_velocity,
            gripper_velocity=gripper_velocity,
            deadman=self.mapping.deadman.pressed(state),
            resume=_button(state, self.mapping.resume_button),
            abort=_button(state, self.mapping.abort_button),
            speed_scale=float(speed_scale),
            connected=True,
            raw_state=state,
        )


class PygameGamepad:
    """Small pygame backend that returns the latest controller snapshot."""

    def __init__(self, *, device_index: int = 0, name_contains: str | None = None):
        self.device_index = int(device_index)
        self.name_contains = name_contains
        self._pygame = None
        self._joystick = None
        self.name = ""
        self.guid = ""

    def connect(self) -> None:
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        # The rollout uses a hidden SDL window, which is never the focused GUI
        # application.  Without this hint SDL can expose the joystick and its
        # neutral snapshot while silently suppressing all later input updates.
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame
        except ImportError as exc:
            raise RuntimeError(
                "Gamepad support requires pygame. Install the project dependencies or run "
                "`python -m pip install pygame`."
            ) from exc

        # pygame.init() also initializes audio and other SDL subsystems and can
        # block on headless robot hosts. A hidden 1x1 display is sufficient for
        # event pumping, together with explicit joystick initialization.
        pygame.display.init()
        pygame.display.set_mode((1, 1), flags=pygame.HIDDEN)
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        if count == 0:
            pygame.joystick.quit()
            pygame.display.quit()
            raise RuntimeError("No SDL gamepad detected")

        selected_index = self.device_index
        if self.name_contains:
            needle = self.name_contains.lower()
            matches: list[int] = []
            for index in range(count):
                candidate = pygame.joystick.Joystick(index)
                candidate.init()
                if needle in candidate.get_name().lower():
                    matches.append(index)
                candidate.quit()
            if not matches:
                pygame.joystick.quit()
                pygame.display.quit()
                raise RuntimeError(
                    f"No gamepad name contains {self.name_contains!r}; SDL found {count} device(s)"
                )
            selected_index = matches[0]
        if selected_index < 0 or selected_index >= count:
            pygame.joystick.quit()
            pygame.display.quit()
            raise RuntimeError(
                f"Gamepad index {selected_index} is out of range; SDL found {count} device(s)"
            )

        joystick = pygame.joystick.Joystick(selected_index)
        joystick.init()
        self._pygame = pygame
        self._joystick = joystick
        self.name = joystick.get_name()
        try:
            self.guid = joystick.get_guid()
        except (AttributeError, pygame.error):
            self.guid = ""

    def close(self) -> None:
        pygame = self._pygame
        joystick = self._joystick
        self._joystick = None
        self._pygame = None
        if joystick is not None:
            try:
                joystick.quit()
            except Exception:
                pass
        if pygame is not None:
            pygame.joystick.quit()
            pygame.display.quit()

    def poll(self) -> RawGamepadState:
        pygame = self._pygame
        joystick = self._joystick
        if pygame is None or joystick is None:
            return RawGamepadState((), (), connected=False, timestamp=time.monotonic(), name=self.name)
        try:
            # event.get() pumps SDL and drains the queue.  Draining prevents a
            # long rollout from accumulating thousands of motion events.
            pygame.event.get()
            if not joystick.get_init():
                raise pygame.error("joystick is no longer initialized")
            return RawGamepadState(
                axes=tuple(float(joystick.get_axis(i)) for i in range(joystick.get_numaxes())),
                buttons=tuple(bool(joystick.get_button(i)) for i in range(joystick.get_numbuttons())),
                connected=True,
                timestamp=time.monotonic(),
                name=self.name,
            )
        except pygame.error:
            return RawGamepadState((), (), connected=False, timestamp=time.monotonic(), name=self.name)

    def description(self) -> dict[str, Any]:
        state = self.poll()
        return {
            "name": self.name,
            "guid": self.guid,
            "device_index": self.device_index,
            "num_axes": len(state.axes),
            "num_buttons": len(state.buttons),
        }

    def __enter__(self) -> "PygameGamepad":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ControlMode(str, Enum):
    POLICY = "policy"
    TAKEOVER = "takeover"
    HOLD = "hold"


@dataclass(frozen=True)
class ControlDecision:
    mode: ControlMode
    target: np.ndarray | None
    event: str | None
    invalidate_policy: bool
    force_policy_query: bool
    stop_rollout: bool


class FreezeAndCorrectController:
    """Arbitrate policy execution and deadman-gated manual joint velocity."""

    def __init__(
        self,
        *,
        joint_speed: np.ndarray,
        gripper_speed: float,
        start_mode: ControlMode = ControlMode.HOLD,
        nominal_frequency: float = 30.0,
        max_dt: float = 0.1,
    ):
        joint_speed = np.asarray(joint_speed, dtype=np.float64)
        if joint_speed.shape != (5,) or np.any(joint_speed <= 0):
            raise ValueError("joint_speed must contain five positive values")
        if gripper_speed <= 0:
            raise ValueError("gripper_speed must be positive")
        if nominal_frequency <= 0 or max_dt <= 0:
            raise ValueError("nominal_frequency and max_dt must be positive")
        self.joint_speed = joint_speed
        self.gripper_speed = float(gripper_speed)
        self.mode = ControlMode(start_mode)
        self.nominal_dt = 1.0 / float(nominal_frequency)
        self.max_dt = float(max_dt)
        self._manual_target: np.ndarray | None = None
        self._last_update: float | None = None
        self._resume_was_pressed = False
        self._abort_was_pressed = False

    def update(
        self,
        command: JointGamepadCommand,
        current_joint_pos: np.ndarray,
        *,
        now: float | None = None,
    ) -> ControlDecision:
        current = np.asarray(current_joint_pos, dtype=np.float64)
        if current.shape != (6,):
            raise ValueError(f"Expected current joint shape (6,), got {current.shape}")
        now = time.monotonic() if now is None else float(now)
        if self._last_update is None:
            dt = self.nominal_dt
        else:
            dt = float(np.clip(now - self._last_update, 0.0, self.max_dt))
        self._last_update = now

        resume_edge = command.resume and not self._resume_was_pressed
        abort_edge = command.abort and not self._abort_was_pressed
        self._resume_was_pressed = command.resume
        self._abort_was_pressed = command.abort

        event: str | None = None
        invalidate_policy = False
        force_policy_query = False
        stop_rollout = False

        if not command.connected:
            self.mode = ControlMode.HOLD
            self._manual_target = current.copy()
            event = "gamepad_disconnected"
            invalidate_policy = True
            stop_rollout = True
        elif abort_edge:
            self.mode = ControlMode.HOLD
            self._manual_target = current.copy()
            event = "abort"
            invalidate_policy = True
            stop_rollout = True
        elif command.deadman:
            if self.mode != ControlMode.TAKEOVER:
                self.mode = ControlMode.TAKEOVER
                self._manual_target = current.copy()
                event = "takeover_start"
                invalidate_policy = True
            assert self._manual_target is not None
            self._manual_target[:5] += (
                command.joint_velocity * self.joint_speed * command.speed_scale * dt
            )
            self._manual_target[5] += (
                command.gripper_velocity * self.gripper_speed * command.speed_scale * dt
            )
        elif self.mode == ControlMode.TAKEOVER:
            self.mode = ControlMode.HOLD
            self._manual_target = current.copy()
            event = "takeover_end_hold"
            invalidate_policy = True
        elif self.mode == ControlMode.HOLD:
            if self._manual_target is None:
                self._manual_target = current.copy()
            if resume_edge:
                self.mode = ControlMode.POLICY
                self._manual_target = None
                event = "policy_resume"
                invalidate_policy = True
                force_policy_query = True

        target = None if self.mode == ControlMode.POLICY else self._manual_target.copy()
        return ControlDecision(
            mode=self.mode,
            target=target,
            event=event,
            invalidate_policy=invalidate_policy,
            force_policy_query=force_policy_query,
            stop_rollout=stop_rollout,
        )

    def acknowledge_executed(self, executed_joint_pos: np.ndarray) -> None:
        """Prevent target wind-up when safety or the robot clips a manual command."""
        if self.mode not in (ControlMode.TAKEOVER, ControlMode.HOLD):
            return
        executed = np.asarray(executed_joint_pos, dtype=np.float64)
        if executed.shape != (6,):
            raise ValueError(f"Expected executed joint shape (6,), got {executed.shape}")
        self._manual_target = executed.copy()
