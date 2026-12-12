from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr

from egomimic.rldb.embodiment.so100 import So100SingleArm
from egomimic.rldb.filters import DatasetFilter
from egomimic.rldb.zarr.zarr_dataset_multi import LocalEpisodeResolver, MultiDataset
from egomimic.rldb.zarr.zarr_writer import ZarrWriter
from egomimic.robot.extract_so101_dagger_training_zarr import make_plans, write_plan
from egomimic.robot.pingti_replay_so101_dagger import SO101DaggerEpisode


def _write_source(path: Path) -> None:
    total = 14
    modes = np.asarray([0, 0, 1, 4, 2, 2, 2, 2, 2, 2, 3, 0, 0, 0], dtype=np.int8)
    intervention = (modes == 2).astype(np.uint8)[:, None]
    base = np.arange(total * 6, dtype=np.float32).reshape(total, 6) / 10.0
    policy = np.full_like(base, np.nan)
    policy[modes == 0] = base[modes == 0] + 1.0
    human = np.full_like(base, np.nan)
    human[modes == 2] = base[modes == 2] + 2.0
    images_1 = np.zeros((total, 12, 16, 3), dtype=np.uint8)
    images_2 = np.zeros_like(images_1)
    for index in range(total):
        images_1[index, ..., 0] = index * 10
        images_1[index, ..., 1] = 30
        images_2[index, ..., 2] = index * 10

    writer = ZarrWriter(
        path,
        embodiment="so100_singlearm",
        fps=10,
        task_name="pick_apricot",
        chunk_timesteps=total,
    )
    writer.annotations = None
    writer.write(
        numeric_data={
            "obs_joint_pos": base,
            "obs_joint_load": base + 100.0,
            "cmd_joint_pos": base + 2.0,
            "policy_cmd_joint_pos": policy,
            "human_cmd_joint_pos": human,
            "so101_joint_pos": base + 3.0,
            "human_joint_delta": human.copy(),
            "intervention_mask": intervention,
            "expert_action_available": intervention.copy(),
            "control_mode_id": modes[:, None],
            "policy_queue_invalidated": np.zeros((total, 1), dtype=np.uint8),
            "frame_index": np.arange(total, dtype=np.int64)[:, None],
            "timestamp_s": np.arange(total, dtype=np.float64)[:, None] / 10.0,
        },
        image_data={
            "images.front_1": images_1,
            "images.front_2": images_2,
        },
        metadata_override={
            "collection_type": "so101_human_intervention_dagger",
            "control_mode_encoding": {
                "policy": 0,
                "aligning": 1,
                "takeover": 2,
                "hold": 3,
                "ready": 4,
            },
        },
    )


class DaggerTrainingExtractionTest(unittest.TestCase):
    def test_intervention_only_output_loads_with_existing_training_stack(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.zarr"
            output_root = root / "training"
            _write_source(source_path)
            source = SO101DaggerEpisode(source_path)
            plans = make_plans(source, output_root=output_root)

            self.assertEqual(len(plans), 1)
            plan = plans[0]
            self.assertEqual(
                (plan.source_intervention_start, plan.source_intervention_stop),
                (4, 10),
            )
            self.assertEqual(plan.total_frames, 6)
            self.assertEqual(write_plan(source, plan, skip_existing=False), "written")

            output_path = Path(plan.output_path)
            group = zarr.open_group(str(output_path), mode="r")
            self.assertEqual(int(group.attrs["total_frames"]), 6)
            self.assertIs(group.attrs["all_frames_expert_labelled"], True)
            self.assertNotIn("train_anchor_mask", group)
            np.testing.assert_array_equal(
                np.asarray(group["source_frame_index"]).reshape(-1),
                np.arange(4, 10),
            )
            np.testing.assert_array_equal(
                np.asarray(group["frame_index"]).reshape(-1), np.arange(6)
            )
            self.assertTrue(np.all(np.asarray(group["intervention_mask"]) == 1))
            self.assertTrue(
                np.all(np.asarray(group["expert_action_available"]) == 1)
            )
            self.assertTrue(
                np.isfinite(np.asarray(group["human_cmd_joint_pos"])).all()
            )

            resolver = LocalEpisodeResolver(
                folder_path=output_root,
                key_map=So100SingleArm.get_keymap(
                    keymap_mode="joint_load_dual_camera",
                    history_horizon=8,
                    history_stride=1,
                    include_action_history=False,
                    history_modalities=["camera"],
                ),
                transform_list=So100SingleArm.get_transform_list(
                    mode="joint_load_dual_camera",
                    chunk_length=100,
                    relative_joint_actions=True,
                ),
            )
            dataset = MultiDataset._from_resolver(
                resolver=resolver,
                filters=DatasetFilter(),
                mode="total",
                valid_ratio=0.0,
            )
            self.assertEqual(len(dataset), 6)
            first = dataset[0]
            last = dataset[5]
            self.assertEqual(
                tuple(first["observations.images.front_img_1"].shape),
                (8, 3, 12, 16),
            )
            self.assertEqual(tuple(first["actions_joint_query_delta"].shape), (100, 6))
            self.assertTrue(
                np.isfinite(last["actions_joint_query_delta"].numpy()).all()
            )


if __name__ == "__main__":
    unittest.main()
