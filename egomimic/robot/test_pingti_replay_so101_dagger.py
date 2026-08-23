from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

import numpy as np

from egomimic.robot.pingti_replay_so101_dagger import (
    DaggerValidationSummary,
    SO101DaggerEpisode,
    contiguous_true_segments,
    parse_args,
    validate_dagger_numeric,
)


def valid_arrays() -> dict[str, np.ndarray]:
    modes = np.asarray([3, 0, 1, 4, 2, 2, 3, 0], dtype=np.int8)
    total = len(modes)
    intervention = (modes == 2).astype(np.uint8)[:, None]
    base = np.arange(total * 6, dtype=np.float32).reshape(total, 6) / 10.0
    policy = np.full((total, 6), np.nan, dtype=np.float32)
    policy[modes == 0] = base[modes == 0]
    human = np.full((total, 6), np.nan, dtype=np.float32)
    human[modes == 2] = base[modes == 2]
    return {
        "obs_joint_pos": base.copy(),
        "obs_joint_load": np.zeros_like(base),
        "cmd_joint_pos": base.copy(),
        "policy_cmd_joint_pos": policy,
        "human_cmd_joint_pos": human.copy(),
        "so101_joint_pos": base.copy(),
        "human_joint_delta": human.copy(),
        "intervention_mask": intervention,
        "expert_action_available": intervention.copy(),
        "control_mode_id": modes[:, None],
        "policy_queue_invalidated": np.zeros((total, 1), dtype=np.uint8),
        "frame_index": np.arange(total, dtype=np.int64)[:, None],
        "timestamp_s": np.arange(total, dtype=np.float64)[:, None] / 30.0,
    }


def valid_attrs() -> dict[str, object]:
    return {
        "total_frames": 8,
        "fps": 30,
        "embodiment": "so100_singlearm",
        "collection_type": "so101_human_intervention_dagger",
    }


class DaggerReplayValidationTest(unittest.TestCase):
    def test_replay_defaults_to_pingti_lite_follower(self) -> None:
        with patch.object(
            sys,
            "argv",
            ["pingti_replay_so101_dagger.py", "--zarr-episode", "fake.zarr"],
        ):
            args = parse_args()
        self.assertEqual(args.robot_type, "pingti_lite_follower")
        self.assertEqual(args.robot_id, "bimanual_pingti_follower_right")

    def test_valid_episode_reports_intervention_segment(self) -> None:
        summary = validate_dagger_numeric(
            valid_arrays(), valid_attrs()
        )
        self.assertEqual(summary.total_frames, 8)
        self.assertEqual(summary.intervention_segments, ((4, 6),))
        self.assertEqual(summary.mode_counts["takeover"], 2)
        self.assertFalse(summary.warnings)

    def test_mask_must_match_takeover_and_human_availability(self) -> None:
        arrays = valid_arrays()
        arrays["intervention_mask"][4] = 0
        with self.assertRaisesRegex(ValueError, "expert_action_available"):
            validate_dagger_numeric(arrays, valid_attrs())

        arrays = valid_arrays()
        arrays["human_cmd_joint_pos"][0] = 0
        with self.assertRaisesRegex(ValueError, "human_cmd_joint_pos"):
            validate_dagger_numeric(arrays, valid_attrs())

    def test_timestamp_and_frame_index_are_checked(self) -> None:
        arrays = valid_arrays()
        arrays["timestamp_s"][3] = arrays["timestamp_s"][2]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_dagger_numeric(arrays, valid_attrs())

        arrays = valid_arrays()
        arrays["frame_index"][3] = 9
        with self.assertRaisesRegex(ValueError, "contiguous"):
            validate_dagger_numeric(arrays, valid_attrs())

    def test_contiguous_segments_and_context_selection(self) -> None:
        self.assertEqual(
            contiguous_true_segments([False, True, True, False, True]),
            ((1, 3), (4, 5)),
        )
        episode = SO101DaggerEpisode.__new__(SO101DaggerEpisode)
        episode.summary = DaggerValidationSummary(
            total_frames=100,
            fps=10.0,
            mode_counts={},
            intervention_segments=((20, 30), (60, 70)),
            max_action_step=(0.0,) * 6,
            warnings=(),
        )
        self.assertEqual(
            episode.selected_range(
                scope="intervention",
                intervention_index=1,
                context_before_s=1.0,
                context_after_s=2.0,
                start_frame=None,
                end_frame=None,
            ),
            (50, 90),
        )


if __name__ == "__main__":
    unittest.main()
