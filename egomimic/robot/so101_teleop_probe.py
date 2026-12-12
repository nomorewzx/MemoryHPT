#!/usr/bin/env python3
"""Record and assess an SO101 arm as a temporary passive teleoperator.

The hardware collection path opens the arm through LeRobot's SO101 leader
interface.  That interface disables motor torque and only reads calibrated
joint positions; this script never connects to or commands the PingTi arm.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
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
ARM_JOINT_NAMES = JOINT_NAMES[:5]
DEFAULT_OUTPUT_DIR = Path("logs/so101_teleop_probe")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="SO101 controller serial port.")
    parser.add_argument(
        "--calibration-file",
        type=Path,
        help=(
            "Existing calibration JSON for this physical SO101. A follower calibration file is "
            "valid because it describes the same motors. The file is never modified."
        ),
    )
    parser.add_argument(
        "--robot-id", default=None, help="Defaults to the calibration filename stem."
    )
    parser.add_argument(
        "--use-degrees",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use degrees for J1-J5. Default matches the PingTi [-100, 100] representation.",
    )
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument(
        "--duration-s",
        type=float,
        default=90.0,
        help="Recording duration. Use 0 to record until Ctrl-C.",
    )
    parser.add_argument("--print-every", type=int, default=15)
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL path.")
    parser.add_argument(
        "--analyze-jsonl",
        type=Path,
        default=None,
        help="Analyze an existing probe JSONL without connecting hardware.",
    )
    parser.add_argument(
        "--operator-ratings",
        nargs=7,
        type=int,
        metavar=("J1", "J2", "J3", "J4", "J5", "GRIPPER", "MULTI"),
        help="Seven 0/1/2 ratings: smooth / usable resistance / unsuitable.",
    )
    parser.add_argument("--abnormal-noise", action="store_true")
    parser.add_argument(
        "--prompt-ratings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prompt for mechanical ratings after collection.",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a position/velocity PNG when matplotlib is available.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the pre-connection safety confirmation.",
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.frequency <= 0:
        raise ValueError("--frequency must be positive")
    if args.duration_s < 0:
        raise ValueError("--duration-s must be non-negative")
    if args.print_every <= 0:
        raise ValueError("--print-every must be positive")
    if args.operator_ratings is not None and any(
        value not in (0, 1, 2) for value in args.operator_ratings
    ):
        raise ValueError("--operator-ratings values must each be 0, 1, or 2")
    if args.analyze_jsonl is None:
        if not args.port:
            raise ValueError("--port is required for hardware collection")
        if args.calibration_file is None:
            raise ValueError(
                "--calibration-file is required; automatic calibration is disabled"
            )


def resolve_calibration(path: Path, robot_id: str | None) -> tuple[Path, str]:
    calibration_file = path.expanduser().resolve()
    if not calibration_file.is_file():
        raise FileNotFoundError(calibration_file)
    resolved_id = calibration_file.stem if robot_id is None else robot_id
    if resolved_id != calibration_file.stem:
        raise ValueError(
            f"--robot-id {resolved_id!r} must match calibration filename stem "
            f"{calibration_file.stem!r}"
        )
    return calibration_file, resolved_id


def default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return DEFAULT_OUTPUT_DIR / f"so101_teleop_probe_{stamp}.jsonl"


def _append_jsonl(handle: Any, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(payload, allow_nan=False) + "\n")


def _positions_from_action(action: dict[str, float]) -> np.ndarray:
    return np.asarray(
        [float(action[f"{name}.pos"]) for name in JOINT_NAMES], dtype=np.float64
    )


def collect(
    *,
    port: str,
    calibration_file: Path,
    robot_id: str,
    use_degrees: bool,
    frequency: float,
    duration_s: float,
    print_every: int,
    output_path: Path,
) -> list[dict[str, Any]]:
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    output_path.parent.mkdir(parents=True, exist_ok=True)
    config = SO101LeaderConfig(
        port=port,
        id=robot_id,
        calibration_dir=calibration_file.parent,
        use_degrees=use_degrees,
    )
    leader = SO101Leader(config)
    if leader.calibration_fpath.resolve() != calibration_file:
        raise RuntimeError(
            f"Resolved LeRobot calibration {leader.calibration_fpath} does not match "
            f"requested file {calibration_file}"
        )

    records: list[dict[str, Any]] = []
    connected = False
    interrupted = False
    period = 1.0 / frequency
    print(f"[so101-probe] output={output_path}")
    print(f"[so101-probe] calibration={calibration_file} use_degrees={use_degrees}")
    print(
        "[so101-probe] connecting in leader mode; all SO101 motor torque will be disabled"
    )

    with output_path.open("w", encoding="utf-8", buffering=1) as handle:
        try:
            # Connect the bus directly instead of SOLeader.connect().  The
            # latter also runs configure_motors(); this diagnostic needs only
            # communication, torque-off, calibration validation, and reads.
            leader.bus.connect()
            connected = True
            leader.bus.disable_torque()
            if not leader.is_calibrated:
                raise RuntimeError(
                    "SO101 motor calibration does not match the selected calibration file. "
                    "The probe will not modify calibration automatically."
                )

            _append_jsonl(
                handle,
                {
                    "event": "start",
                    "wall_time": time.time(),
                    "port": port,
                    "robot_id": robot_id,
                    "calibration_file": str(calibration_file),
                    "use_degrees": use_degrees,
                    "target_frequency_hz": frequency,
                    "joint_names": list(JOINT_NAMES),
                    "torque_enabled": False,
                },
            )
            print("[so101-probe] recording started; press Ctrl-C to finish early")
            start = time.monotonic()
            next_tick = start
            sample_index = 0
            while duration_s == 0 or time.monotonic() - start < duration_s:
                read_start = time.perf_counter()
                action = leader.get_action()
                read_ms = (time.perf_counter() - read_start) * 1000.0
                now = time.monotonic()
                positions = _positions_from_action(action)
                record = {
                    "event": "sample",
                    "index": sample_index,
                    "wall_time": time.time(),
                    "elapsed_s": now - start,
                    "read_ms": read_ms,
                    "joint_pos": positions.tolist(),
                }
                records.append(record)
                _append_jsonl(handle, record)
                if sample_index % print_every == 0:
                    print(
                        f"\r[so101-probe] t={record['elapsed_s']:6.1f}s "
                        f"q={np.round(positions, 2).tolist()} read_ms={read_ms:.1f}",
                        end="",
                        flush=True,
                    )
                sample_index += 1
                next_tick += period
                time.sleep(max(0.0, next_tick - time.monotonic()))
        except KeyboardInterrupt:
            interrupted = True
            print("\n[so101-probe] interrupted by user")
        finally:
            if connected:
                try:
                    leader.disable_torque()
                except AttributeError:
                    leader.bus.disable_torque()
                try:
                    leader.disconnect()
                except Exception as exc:
                    print(f"\n[so101-probe] warning: disconnect failed: {exc}")
            _append_jsonl(
                handle,
                {
                    "event": "end",
                    "wall_time": time.time(),
                    "samples": len(records),
                    "interrupted": interrupted,
                    "torque_enabled": False,
                },
            )
    print("\n[so101-probe] finished; SO101 is limp. Support it before removing power.")
    return records


def load_probe(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = path.expanduser().resolve()
    samples: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on {path}:{line_number}: {exc}"
                ) from exc
            if record.get("event") == "start":
                metadata = record
            elif record.get("event") == "sample":
                samples.append(record)
    return samples, metadata


def _unwrap_wrist_roll(q: np.ndarray, *, use_degrees: bool) -> np.ndarray:
    unwrapped = q.copy()
    period = 360.0 if use_degrees else 200.0
    unwrapped[:, 4] = np.unwrap(unwrapped[:, 4], period=period)
    return unwrapped


def analyze_samples(
    samples: list[dict[str, Any]],
    *,
    target_frequency_hz: float,
    use_degrees: bool,
) -> dict[str, Any]:
    if len(samples) < 3:
        raise ValueError("At least three samples are required for analysis")
    t = np.asarray([float(row["elapsed_s"]) for row in samples], dtype=np.float64)
    q = np.asarray([row["joint_pos"] for row in samples], dtype=np.float64)
    if q.shape != (len(samples), len(JOINT_NAMES)):
        raise ValueError(
            f"Expected joint array shape ({len(samples)}, 6), got {q.shape}"
        )
    if np.any(~np.isfinite(t)) or np.any(~np.isfinite(q)):
        raise ValueError("Probe contains non-finite timestamps or positions")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Probe timestamps must be strictly increasing")

    q_unwrapped = _unwrap_wrist_roll(q, use_degrees=use_degrees)
    dq = np.diff(q_unwrapped, axis=0)
    velocity = dq / dt[:, None]
    read_ms = np.asarray(
        [float(row.get("read_ms", 0.0)) for row in samples], dtype=np.float64
    )
    achieved_hz = float((len(samples) - 1) / (t[-1] - t[0]))
    expected_dt = 1.0 / target_frequency_hz
    dropped_fraction = float(np.mean(dt > 1.5 * expected_dt))
    sampling_pass = bool(
        achieved_hz >= 0.8 * target_frequency_hz and dropped_fraction <= 0.05
    )

    motion_velocity_threshold = 0.5
    discontinuity_step_thresholds = np.asarray(
        [8.0, 8.0, 8.0, 8.0, 12.0, 15.0], dtype=np.float64
    )
    active = np.abs(velocity) >= motion_velocity_threshold
    joint_metrics: dict[str, dict[str, Any]] = {}
    all_discontinuities = 0
    sufficiently_exercised: list[str] = []
    for index, name in enumerate(JOINT_NAMES):
        values = q_unwrapped[:, index]
        steps = np.abs(dq[:, index])
        speeds = np.abs(velocity[:, index])
        active_speeds = speeds[active[:, index]]
        nonzero_steps = steps[steps >= 0.02]
        discontinuities = int(np.sum(steps > discontinuity_step_thresholds[index]))
        all_discontinuities += discontinuities
        robust_range = float(np.percentile(values, 99) - np.percentile(values, 1))
        if robust_range >= 5.0:
            sufficiently_exercised.append(name)
        joint_metrics[name] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "robust_range_p01_p99": robust_range,
            "active_fraction": float(np.mean(active[:, index])),
            "active_speed_p50": (
                float(np.percentile(active_speeds, 50)) if active_speeds.size else 0.0
            ),
            "active_speed_p95": (
                float(np.percentile(active_speeds, 95)) if active_speeds.size else 0.0
            ),
            "nonzero_step_p50": (
                float(np.percentile(nonzero_steps, 50)) if nonzero_steps.size else 0.0
            ),
            "max_step": float(np.max(steps)),
            "discontinuity_count": discontinuities,
        }

    simultaneous_arm_joints = np.sum(active[:, :5], axis=1)
    arm_required = set(ARM_JOINT_NAMES[:4])
    exercised = set(sufficiently_exercised)
    coverage_pass = arm_required.issubset(exercised)
    continuity_pass = all_discontinuities == 0
    multi_joint_fraction_2plus = float(np.mean(simultaneous_arm_joints >= 2))
    telemetry_candidate = bool(sampling_pass and coverage_pass and continuity_pass)
    reasons: list[str] = []
    if not sampling_pass:
        reasons.append("sampling timing is unstable")
    if not coverage_pass:
        missing = sorted(arm_required - exercised)
        reasons.append(f"insufficient movement for {missing}")
    if not continuity_pass:
        reasons.append(f"detected {all_discontinuities} encoder discontinuities")
    if telemetry_candidate and multi_joint_fraction_2plus < 0.05:
        reasons.append("little simultaneous multi-joint motion was demonstrated")

    return {
        "schema_version": 1,
        "samples": len(samples),
        "duration_s": float(t[-1] - t[0]),
        "target_frequency_hz": float(target_frequency_hz),
        "achieved_frequency_hz": achieved_hz,
        "dt_ms_p50": float(np.percentile(dt, 50) * 1000.0),
        "dt_ms_p95": float(np.percentile(dt, 95) * 1000.0),
        "dt_ms_max": float(np.max(dt) * 1000.0),
        "read_ms_p50": float(np.percentile(read_ms, 50)),
        "read_ms_p95": float(np.percentile(read_ms, 95)),
        "dropped_frame_fraction": dropped_fraction,
        "use_degrees": bool(use_degrees),
        "sampling_pass": sampling_pass,
        "coverage_pass": coverage_pass,
        "continuity_pass": continuity_pass,
        "telemetry_candidate": telemetry_candidate,
        "sufficiently_exercised_joints": sufficiently_exercised,
        "multi_joint_fraction_2plus": multi_joint_fraction_2plus,
        "multi_joint_fraction_3plus": float(np.mean(simultaneous_arm_joints >= 3)),
        "joint_metrics": joint_metrics,
        "telemetry_reasons": reasons,
        "limitations": [
            "Encoder telemetry cannot measure manual force, gearbox friction, fatigue, or comfort.",
            "The discontinuity threshold is a diagnostic heuristic, not a mechanical safety limit.",
        ],
    }


def prompt_operator_ratings() -> tuple[list[int] | None, bool]:
    print(
        "\nRate resistance: 0=smooth, 1=usable resistance, 2=stiff/stick-slip/unsuitable."
    )
    print(
        "Enter seven values for J1 J2 J3 J4 J5 gripper multi-joint, or press ENTER to skip."
    )
    while True:
        raw = input("ratings> ").strip()
        if not raw:
            return None, False
        try:
            ratings = [int(item) for item in raw.split()]
        except ValueError:
            print("Please enter integers only.")
            continue
        if len(ratings) != 7 or any(value not in (0, 1, 2) for value in ratings):
            print("Expected exactly seven values, each 0, 1, or 2.")
            continue
        abnormal = (
            input("Any clicking, grinding, or abnormal noise? [y/N] ").strip().lower()
        )
        return ratings, abnormal in ("y", "yes")


def add_operator_assessment(
    summary: dict[str, Any], ratings: list[int] | None, abnormal_noise: bool
) -> None:
    if ratings is None:
        summary["operator_assessment"] = None
        summary["overall_verdict"] = (
            "telemetry_candidate_mechanical_rating_required"
            if summary["telemetry_candidate"]
            else "inconclusive_or_not_ready"
        )
        return
    rating_map = dict(zip((*JOINT_NAMES, "multi_joint"), ratings, strict=True))
    hard_failure = abnormal_noise or any(
        rating_map[name] == 2 for name in ARM_JOINT_NAMES[:4]
    )
    hybrid_gripper = rating_map["gripper"] == 2 and not hard_failure
    if hard_failure:
        verdict = "not_suitable_as_manual_leader"
    elif not summary["telemetry_candidate"]:
        verdict = "inconclusive_or_not_ready"
    elif rating_map["multi_joint"] == 2:
        verdict = "not_suitable_as_manual_leader"
    elif hybrid_gripper:
        verdict = "candidate_with_separate_gripper_control"
    else:
        verdict = "candidate_for_low_speed_follow_test"
    summary["operator_assessment"] = {
        "ratings": rating_map,
        "abnormal_noise": abnormal_noise,
    }
    summary["overall_verdict"] = verdict


def write_report(summary: dict[str, Any], path: Path, jsonl_path: Path) -> None:
    verdict_labels = {
        "candidate_for_low_speed_follow_test": "候选可用：可以进入低速 SO101→PingTi 跟随测试",
        "candidate_with_separate_gripper_control": "候选可用：建议夹爪继续使用独立控制",
        "telemetry_candidate_mechanical_rating_required": "遥测通过，但仍需机械手感评分",
        "not_suitable_as_manual_leader": "不适合作为手动 leader",
        "inconclusive_or_not_ready": "数据不足或存在遥测问题，暂不进入跟随测试",
    }
    lines = [
        "# SO101 temporary-leader qualification",
        "",
        f"- Source: `{jsonl_path}`",
        f"- Verdict: **{verdict_labels[summary['overall_verdict']]}**",
        f"- Samples: {summary['samples']} over {summary['duration_s']:.1f} s",
        (
            f"- Sampling: {summary['achieved_frequency_hz']:.2f} Hz "
            f"(p95 dt {summary['dt_ms_p95']:.1f} ms, "
            f"dropped {summary['dropped_frame_fraction'] * 100:.2f}%)"
        ),
        f"- Multi-joint active (2+): {summary['multi_joint_fraction_2plus'] * 100:.1f}%",
        f"- Multi-joint active (3+): {summary['multi_joint_fraction_3plus'] * 100:.1f}%",
        "",
        "## Joint telemetry",
        "",
        "| Joint | Robust range | Active | Speed p50 | Speed p95 | Max step | Discontinuities |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in JOINT_NAMES:
        metric = summary["joint_metrics"][name]
        lines.append(
            f"| {name} | {metric['robust_range_p01_p99']:.2f} | "
            f"{metric['active_fraction'] * 100:.1f}% | {metric['active_speed_p50']:.2f} | "
            f"{metric['active_speed_p95']:.2f} | {metric['max_step']:.2f} | "
            f"{metric['discontinuity_count']} |"
        )
    lines.extend(["", "## Notes", ""])
    reasons = summary["telemetry_reasons"] or ["No telemetry blocking issue detected."]
    lines.extend(f"- {reason}" for reason in reasons)
    lines.extend(f"- {limitation}" for limitation in summary["limitations"])
    if summary["operator_assessment"] is not None:
        lines.append(f"- Operator ratings: {summary['operator_assessment']['ratings']}")
        lines.append(
            f"- Abnormal noise: {summary['operator_assessment']['abnormal_noise']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(
    samples: list[dict[str, Any]], path: Path, *, use_degrees: bool
) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib is not installed; skipped plot"
    t = np.asarray([float(row["elapsed_s"]) for row in samples], dtype=np.float64)
    q = np.asarray([row["joint_pos"] for row in samples], dtype=np.float64)
    q = _unwrap_wrist_roll(q, use_degrees=use_degrees)
    dt = np.diff(t)
    velocity = np.diff(q, axis=0) / dt[:, None]
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for index, name in enumerate(JOINT_NAMES):
        axes[0].plot(t, q[:, index], label=name, linewidth=1.0)
        axes[1].plot(t[1:], velocity[:, index], label=name, linewidth=0.8)
    axes[0].set_ylabel("Position (deg)" if use_degrees else "Position (normalized)")
    axes[1].set_ylabel("Velocity")
    axes[1].set_xlabel("Elapsed time (s)")
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[0].legend(ncol=3)
    fig.suptitle("SO101 passive teleoperator probe")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return None


def analyze_and_write(
    *,
    jsonl_path: Path,
    samples: list[dict[str, Any]],
    target_frequency_hz: float,
    use_degrees: bool,
    ratings: list[int] | None,
    abnormal_noise: bool,
    make_plot: bool,
) -> dict[str, Any]:
    summary = analyze_samples(
        samples,
        target_frequency_hz=target_frequency_hz,
        use_degrees=use_degrees,
    )
    add_operator_assessment(summary, ratings, abnormal_noise)
    summary_path = jsonl_path.with_suffix(".summary.json")
    report_path = jsonl_path.with_suffix(".report.md")
    plot_path = jsonl_path.with_suffix(".png")
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(summary, report_path, jsonl_path)
    plot_warning = (
        write_plot(samples, plot_path, use_degrees=use_degrees) if make_plot else None
    )
    print(f"[so101-probe] summary={summary_path}")
    print(f"[so101-probe] report={report_path}")
    if make_plot and plot_warning is None:
        print(f"[so101-probe] plot={plot_path}")
    elif plot_warning:
        print(f"[so101-probe] {plot_warning}")
    print(f"[so101-probe] verdict={summary['overall_verdict']}")
    return summary


def main() -> None:
    args = parse_args()
    _validate_args(args)
    ratings = list(args.operator_ratings) if args.operator_ratings is not None else None
    abnormal_noise = bool(args.abnormal_noise)

    if args.analyze_jsonl is not None:
        jsonl_path = args.analyze_jsonl.expanduser().resolve()
        samples, metadata = load_probe(jsonl_path)
        target_frequency_hz = float(metadata.get("target_frequency_hz", args.frequency))
        use_degrees = bool(metadata.get("use_degrees", args.use_degrees))
    else:
        calibration_file, robot_id = resolve_calibration(
            args.calibration_file, args.robot_id
        )
        if not args.yes:
            print(
                "Support the SO101 arm before continuing; it may drop when torque is disabled."
            )
            print(
                "Keep hands clear of pinch points. This script will never enable torque."
            )
            print("Before the timer ends, place the limp arm in a supported rest pose.")
            input(
                "Press ENTER to connect and disable SO101 torque, or Ctrl-C to cancel... "
            )
        jsonl_path = (args.output or default_output_path()).expanduser().resolve()
        samples = collect(
            port=args.port,
            calibration_file=calibration_file,
            robot_id=robot_id,
            use_degrees=args.use_degrees,
            frequency=args.frequency,
            duration_s=args.duration_s,
            print_every=args.print_every,
            output_path=jsonl_path,
        )
        target_frequency_hz = args.frequency
        use_degrees = args.use_degrees

    if ratings is None and args.prompt_ratings:
        ratings, prompted_abnormal_noise = prompt_operator_ratings()
        abnormal_noise = abnormal_noise or prompted_abnormal_noise
    analyze_and_write(
        jsonl_path=jsonl_path,
        samples=samples,
        target_frequency_hz=target_frequency_hz,
        use_degrees=use_degrees,
        ratings=ratings,
        abnormal_noise=abnormal_noise,
        make_plot=args.plot,
    )


if __name__ == "__main__":
    main()
