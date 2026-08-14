import threading
import time
import unittest
from collections import deque

import numpy as np
import torch

from egomimic.robot.so100_hpt_receding_rollout import SO100HPTPolicy
from egomimic.robot.so100_hpt_receding_rollout_async_resnet import (
    AsyncObservationEncoder,
)


def submit(worker: AsyncObservationEncoder) -> int:
    return worker.submit(
        image=None,
        wrist_image=None,
        policy_state=None,
        extra_raw_states={},
        timestamp=time.monotonic(),
    )


class AsyncObservationEncoderTest(unittest.TestCase):
    def test_processes_packets_in_order_without_drops(self):
        seen = []
        worker = AsyncObservationEncoder(
            lambda packet: seen.append(packet.sequence),
            queue_size=4,
        )
        try:
            sequences = []
            for _ in range(6):
                sequence = submit(worker)
                sequences.append(sequence)
                worker.wait_for(sequence, timeout_s=1.0)

            self.assertEqual(seen, sequences)
            self.assertEqual(worker.summary()["dropped"], 0)
        finally:
            worker.close()

    def test_full_queue_drops_oldest_pending_and_keeps_latest(self):
        started = threading.Event()
        release = threading.Event()
        seen = []

        def callback(packet):
            if packet.sequence == 0:
                started.set()
                self.assertTrue(release.wait(timeout=1.0))
            seen.append(packet.sequence)

        worker = AsyncObservationEncoder(callback, queue_size=2)
        try:
            self.assertEqual(submit(worker), 0)
            self.assertTrue(started.wait(timeout=1.0))
            self.assertEqual(submit(worker), 1)
            self.assertEqual(submit(worker), 2)
            latest = submit(worker)
            self.assertEqual(latest, 3)
            release.set()
            worker.wait_for(latest, timeout_s=1.0)

            self.assertEqual(seen, [0, 2, 3])
            self.assertEqual(worker.summary()["dropped"], 1)
        finally:
            release.set()
            worker.close()


class ObservationOnlyHistoryCompatibilityTest(unittest.TestCase):
    def test_omits_untrained_action_history(self):
        policy = SO100HPTPolicy.__new__(SO100HPTPolicy)
        policy.uses_temporal_history = True
        policy.history_actions_enabled = False
        policy.history_horizon = 4
        policy.history_stride = 1
        policy.action_horizon = 100
        policy.action_dim = 6
        policy.embodiment_name = "so100_singlearm"
        policy.raw_state_key = "observations.state.joint_pos"
        policy.raw_action_key = "actions_joint"
        policy.expected_raw_proprio_keys = {
            "joint_pos": "observations.state.joint_pos",
            "joint_load": "observations.state.joint_load",
        }
        policy.expected_camera_keys = ["front_img_1", "front_img_2"]
        policy.history_raw_action_keys = ["observations.history.actions_joint"]
        policy._executed_action_history = deque(maxlen=4)
        encoded = torch.zeros(1, 1, 1, 2, 3)
        policy._observation_history = deque(
            [
                {
                    "encoded_cameras": {
                        "front_img_1": encoded,
                        "front_img_2": encoded,
                    },
                    "raw_states": {
                        "observations.state.joint_pos": np.ones(6, dtype=np.float32),
                        "observations.state.joint_load": np.full(6, 2.0, dtype=np.float32),
                    },
                    "timestamp": 1.0,
                }
            ],
            maxlen=4,
        )

        policy.record_executed_action(np.full(6, 3.0, dtype=np.float32))
        raw_batch, encoded_cameras = policy._history_inputs()
        sample = raw_batch["so100_singlearm"]

        self.assertEqual(len(policy._executed_action_history), 0)
        self.assertNotIn("observations.history.actions_joint", sample)
        self.assertNotIn("history_action_pad_mask", sample)
        self.assertEqual(tuple(sample["actions_joint"].shape), (1, 100, 6))
        self.assertEqual(
            tuple(sample["observations.state.joint_pos"].shape),
            (1, 4, 6),
        )
        self.assertEqual(
            sample["history_pad_mask"].tolist(),
            [[False, False, False, True]],
        )
        self.assertEqual(tuple(encoded_cameras["front_img_1"].shape[:2]), (1, 4))

    def test_camera_only_history_keeps_proprio_current_only(self):
        policy = SO100HPTPolicy.__new__(SO100HPTPolicy)
        policy.uses_temporal_history = True
        policy.history_actions_enabled = False
        policy.history_horizon = 4
        policy.history_stride = 1
        policy.action_horizon = 100
        policy.action_dim = 6
        policy.embodiment_name = "so100_singlearm"
        policy.raw_state_key = "observations.state.joint_pos"
        policy.raw_action_key = "actions_joint"
        policy.expected_raw_proprio_keys = {
            "joint_pos": "observations.state.joint_pos",
            "joint_load": "observations.state.joint_load",
        }
        policy.expected_camera_keys = ["front_img_1", "front_img_2"]
        policy.history_proprio_keys = set()
        policy.history_camera_keys = {"front_img_1", "front_img_2"}
        policy.history_raw_action_keys = []
        policy._executed_action_history = deque(maxlen=4)
        encoded = torch.zeros(1, 1, 1, 2, 3)
        policy._observation_history = deque(
            [
                {
                    "encoded_cameras": {
                        "front_img_1": encoded,
                        "front_img_2": encoded,
                    },
                    "raw_states": {
                        "observations.state.joint_pos": np.ones(
                            6, dtype=np.float32
                        ),
                        "observations.state.joint_load": np.full(
                            6, 2.0, dtype=np.float32
                        ),
                    },
                    "timestamp": 1.0,
                }
            ],
            maxlen=4,
        )

        raw_batch, encoded_cameras = policy._history_inputs()
        sample = raw_batch["so100_singlearm"]

        self.assertEqual(
            tuple(sample["observations.state.joint_pos"].shape),
            (1, 6),
        )
        self.assertEqual(
            tuple(sample["observations.state.joint_load"].shape),
            (1, 6),
        )
        self.assertNotIn("history_action_pad_mask", sample)
        self.assertEqual(tuple(encoded_cameras["front_img_1"].shape[:2]), (1, 4))


if __name__ == "__main__":
    unittest.main()
