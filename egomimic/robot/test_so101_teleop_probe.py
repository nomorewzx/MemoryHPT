from __future__ import annotations

import unittest

import numpy as np

from egomimic.robot.so101_teleop_probe import (
    JOINT_NAMES,
    add_operator_assessment,
    analyze_samples,
)


def synthetic_samples(*, discontinuity: bool = False) -> list[dict]:
    frequency = 30.0
    t = np.arange(0.0, 12.0, 1.0 / frequency)
    q = np.stack(
        [
            15.0 * np.sin(0.7 * t),
            12.0 * np.sin(0.6 * t + 0.3),
            10.0 * np.sin(0.8 * t + 0.7),
            8.0 * np.sin(0.9 * t + 1.0),
            20.0 * np.sin(0.5 * t),
            30.0 + 20.0 * np.sin(0.4 * t),
        ],
        axis=1,
    )
    if discontinuity:
        q[180:, 0] += 25.0
    return [
        {
            "event": "sample",
            "index": index,
            "elapsed_s": float(timestamp),
            "read_ms": 2.0,
            "joint_pos": values.tolist(),
        }
        for index, (timestamp, values) in enumerate(zip(t, q, strict=True))
    ]


class SO101TeleopProbeAnalysisTest(unittest.TestCase):
    def test_smooth_multijoint_trace_is_telemetry_candidate(self) -> None:
        summary = analyze_samples(
            synthetic_samples(), target_frequency_hz=30.0, use_degrees=False
        )
        self.assertTrue(summary["sampling_pass"])
        self.assertTrue(summary["coverage_pass"])
        self.assertTrue(summary["continuity_pass"])
        self.assertTrue(summary["telemetry_candidate"])
        self.assertGreater(summary["multi_joint_fraction_3plus"], 0.1)

    def test_discontinuity_blocks_candidate(self) -> None:
        summary = analyze_samples(
            synthetic_samples(discontinuity=True),
            target_frequency_hz=30.0,
            use_degrees=False,
        )
        self.assertFalse(summary["continuity_pass"])
        self.assertFalse(summary["telemetry_candidate"])
        self.assertEqual(
            summary["joint_metrics"][JOINT_NAMES[0]]["discontinuity_count"], 1
        )

    def test_mechanical_rating_can_reject_smooth_telemetry(self) -> None:
        summary = analyze_samples(
            synthetic_samples(), target_frequency_hz=30.0, use_degrees=False
        )
        add_operator_assessment(summary, [0, 0, 2, 0, 0, 0, 0], False)
        self.assertEqual(summary["overall_verdict"], "not_suitable_as_manual_leader")

    def test_stiff_gripper_can_use_hybrid_control(self) -> None:
        summary = analyze_samples(
            synthetic_samples(), target_frequency_hz=30.0, use_degrees=False
        )
        add_operator_assessment(summary, [0, 1, 0, 1, 0, 2, 1], False)
        self.assertEqual(
            summary["overall_verdict"], "candidate_with_separate_gripper_control"
        )


if __name__ == "__main__":
    unittest.main()
