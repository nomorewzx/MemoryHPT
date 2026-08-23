"""Inspect or interactively calibrate a pygame/SDL gamepad mapping."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from egomimic.robot.joint_gamepad import (
    AxisBinding,
    ControlBinding,
    GamepadMapper,
    GamepadMapping,
    GamepadMappingError,
    PygameGamepad,
    RawGamepadState,
)


def _sample(device: PygameGamepad, duration: float, frequency: float = 120.0) -> list[RawGamepadState]:
    samples: list[RawGamepadState] = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        state = device.poll()
        if not state.connected:
            raise RuntimeError("Gamepad disconnected during calibration")
        samples.append(state)
        time.sleep(1.0 / frequency)
    return samples


def _neutral(device: PygameGamepad) -> RawGamepadState:
    input("Release every stick, trigger, and button, then press Enter: ")
    state = device.poll()
    if not state.connected:
        raise RuntimeError("Gamepad is disconnected")
    return state


def _capture_axis(
    device: PygameGamepad,
    *,
    label: str,
    unused_axes: set[int],
    duration: float,
) -> AxisBinding:
    baseline = _neutral(device)
    input(f"Press Enter, then move and hold {label} for {duration:.1f}s: ")
    samples = _sample(device, duration)
    if not samples:
        raise RuntimeError("No gamepad samples captured")
    baseline_axes = np.asarray(baseline.axes, dtype=np.float64)
    values = np.asarray([sample.axes for sample in samples], dtype=np.float64)
    if values.shape[1] != baseline_axes.shape[0]:
        raise RuntimeError("Controller axis count changed during calibration")
    max_delta = np.max(np.abs(values - baseline_axes[None, :]), axis=0)
    for index in range(len(max_delta)):
        if index not in unused_axes:
            max_delta[index] = -1.0
    axis_index = int(np.argmax(max_delta))
    if max_delta[axis_index] < 0.35:
        raise RuntimeError(f"No clear axis motion detected for {label}; try again")
    relative = values[:, axis_index] - baseline_axes[axis_index]
    peak = float(relative[int(np.argmax(np.abs(relative)))])
    sign = 1.0 if peak > 0 else -1.0
    unused_axes.remove(axis_index)
    print(f"  captured axis={axis_index} sign={sign:+.0f} excursion={max_delta[axis_index]:.3f}")
    return AxisBinding(axis_index, sign)


def _capture_control(
    device: PygameGamepad,
    *,
    label: str,
    duration: float,
) -> ControlBinding:
    baseline = _neutral(device)
    input(f"Press Enter, then fully press and hold {label} for {duration:.1f}s: ")
    samples = _sample(device, duration)
    newly_pressed = [
        index
        for index in range(len(baseline.buttons))
        if not baseline.buttons[index] and any(sample.buttons[index] for sample in samples)
    ]
    baseline_axes = np.asarray(baseline.axes, dtype=np.float64)
    values = np.asarray([sample.axes for sample in samples], dtype=np.float64)
    max_delta = np.max(np.abs(values - baseline_axes[None, :]), axis=0)
    axis_index = int(np.argmax(max_delta)) if len(max_delta) else -1
    axis_excursion = float(max_delta[axis_index]) if axis_index >= 0 else 0.0
    if axis_excursion >= 0.35:
        relative = values[:, axis_index] - baseline_axes[axis_index]
        peak_index = int(np.argmax(np.abs(relative)))
        active = float(values[peak_index, axis_index])
        binding = ControlBinding(
            "axis",
            axis_index,
            rest=float(baseline_axes[axis_index]),
            active=active,
        )
        print(
            f"  captured axis={axis_index} rest={binding.rest:.3f} active={binding.active:.3f}"
        )
        return binding
    if newly_pressed:
        binding = ControlBinding("button", newly_pressed[0])
        print(f"  captured button={binding.index}")
        return binding
    raise RuntimeError(f"No clear button or trigger motion detected for {label}; try again")


def _capture_button(device: PygameGamepad, *, label: str, duration: float) -> int:
    baseline = _neutral(device)
    input(f"Press Enter, then press and hold {label} for {duration:.1f}s: ")
    samples = _sample(device, duration)
    newly_pressed = [
        index
        for index in range(len(baseline.buttons))
        if not baseline.buttons[index] and any(sample.buttons[index] for sample in samples)
    ]
    if not newly_pressed:
        raise RuntimeError(f"No button detected for {label}; try again")
    print(f"  captured button={newly_pressed[0]}")
    return newly_pressed[0]


def guided_mapping(device: PygameGamepad, *, duration: float) -> GamepadMapping:
    print("\nGuided mapping assigns positive semantic directions, not final robot joint signs.")
    print("Robot direction must still be verified later with motors disabled or at very low speed.\n")
    state = device.poll()
    unused_axes = set(range(len(state.axes)))
    axes = (
        _capture_axis(device, label="LEFT STICK RIGHT (J1 +)", unused_axes=unused_axes, duration=duration),
        _capture_axis(device, label="LEFT STICK UP (J2 +)", unused_axes=unused_axes, duration=duration),
        _capture_axis(device, label="RIGHT STICK UP (J3 +)", unused_axes=unused_axes, duration=duration),
        _capture_axis(device, label="RIGHT STICK RIGHT (J4 +)", unused_axes=unused_axes, duration=duration),
    )
    deadman = _capture_control(device, label="LT / DEADMAN", duration=duration)
    speed = _capture_control(device, label="RT / SPEED", duration=duration)
    return GamepadMapping(
        joint_axes=axes,
        deadman=deadman,
        speed=speed,
        joint_5_negative_button=_capture_button(device, label="J5 NEGATIVE (LB or L4)", duration=duration),
        joint_5_positive_button=_capture_button(device, label="J5 POSITIVE (RB or R4)", duration=duration),
        gripper_close_button=_capture_button(device, label="GRIPPER CLOSE (A)", duration=duration),
        gripper_open_button=_capture_button(device, label="GRIPPER OPEN (B)", duration=duration),
        resume_button=_capture_button(
            device, label="POLICY RESUME (MENU; XInput START)", duration=duration
        ),
        abort_button=_capture_button(
            device, label="ABORT (VIEW; XInput BACK/SELECT)", duration=duration
        ),
    )


def watch(device: PygameGamepad, mapping: GamepadMapping | None, frequency: float) -> None:
    mapper = None if mapping is None else GamepadMapper(mapping)
    print("Watching controller. Press Ctrl-C to stop.")
    try:
        while True:
            state = device.poll()
            pressed = [index for index, value in enumerate(state.buttons) if value]
            line = f"axes={np.round(state.axes, 3).tolist()} buttons={pressed}"
            if mapper is not None:
                try:
                    command = mapper.map(state)
                    line += (
                        f" | joint={np.round(command.joint_velocity, 3).tolist()}"
                        f" grip={command.gripper_velocity:+.0f} deadman={command.deadman}"
                        f" resume={command.resume} abort={command.abort} speed={command.speed_scale:.2f}"
                    )
                except GamepadMappingError as exc:
                    line += f" | MAPPING ERROR: {exc}"
            print("\r" + line.ljust(180), end="", flush=True)
            if not state.connected:
                raise RuntimeError("Gamepad disconnected")
            time.sleep(1.0 / frequency)
    except KeyboardInterrupt:
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--name-contains", default=None)
    parser.add_argument("--config", default=None, help="Existing mapping to visualize")
    parser.add_argument("--guided-output", default=None, help="Interactively create this JSON mapping")
    parser.add_argument("--write-default", default=None, help="Write the conventional XInput mapping and exit")
    parser.add_argument("--capture-seconds", type=float, default=2.0)
    parser.add_argument("--watch-hz", type=float, default=20.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.capture_seconds <= 0 or args.watch_hz <= 0:
        raise ValueError("Capture duration and watch frequency must be positive")
    if args.write_default:
        path = GamepadMapping.default_8bitdo_ultimate_2c_xinput().save(args.write_default)
        print(f"Wrote conventional XInput mapping to {path}")
        return

    device = PygameGamepad(device_index=args.device_index, name_contains=args.name_contains)
    with device:
        print(f"Connected gamepad: {device.description()}")
        mapping = GamepadMapping.load(args.config) if args.config else None
        if args.guided_output:
            mapping = guided_mapping(device, duration=args.capture_seconds)
            path = mapping.save(Path(args.guided_output))
            print(f"Saved calibrated mapping to {path}")
        watch(device, mapping, args.watch_hz)


if __name__ == "__main__":
    main()
