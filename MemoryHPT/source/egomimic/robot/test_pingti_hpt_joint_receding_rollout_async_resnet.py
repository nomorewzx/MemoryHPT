import argparse
import sys
import unittest
from unittest.mock import patch

from egomimic.robot import pingti_hpt_joint_receding_rollout as sync_rollout
from egomimic.robot import (
    pingti_hpt_joint_receding_rollout_async_resnet as async_rollout,
)


class PingtiAsyncRolloutEntryPointTest(unittest.TestCase):
    def test_stuck_counter_matches_so100_joint_motion_heuristic(self):
        counter, command, motion = sync_rollout.update_stuck_counter(
            current_joint_pos=[0, 0, 0, 0, 0, 10],
            safe_target=[2, 0, 0, 0, 0, 10],
            previous_observed_q=[0, 0, 0, 0, 0],
            previous_counter=2,
            action="warn",
            command_threshold=1.0,
            motion_threshold=0.05,
        )
        self.assertEqual(counter, 3)
        self.assertEqual(command, 2.0)
        self.assertEqual(motion, 0.0)

        moving_counter, _, moving = sync_rollout.update_stuck_counter(
            current_joint_pos=[0.2, 0, 0, 0, 0, 10],
            safe_target=[2, 0, 0, 0, 0, 10],
            previous_observed_q=[0, 0, 0, 0, 0],
            previous_counter=3,
            action="warn",
            command_threshold=1.0,
            motion_threshold=0.05,
        )
        self.assertEqual(moving_counter, 0)
        self.assertEqual(moving, 0.2)

    def test_splits_pingti_and_async_arguments(self):
        argv = [
            "pingti_async.py",
            "--checkpoint",
            "/tmp/history8.ckpt",
            "--robot-type",
            "pingti_follower",
            "--no-use-history-actions",
            "--async-resnet-queue-size",
            "12",
            "--async-resnet-query-timeout-s",
            "3.5",
        ]
        with patch.object(sys, "argv", argv):
            rollout_args, async_args = async_rollout._split_args()

        self.assertEqual(rollout_args.checkpoint, "/tmp/history8.ckpt")
        self.assertEqual(rollout_args.robot_type, "pingti_follower")
        self.assertFalse(rollout_args.use_history_actions)
        self.assertEqual(async_args.async_resnet_queue_size, 12)
        self.assertEqual(async_args.async_resnet_query_timeout_s, 3.5)

    def test_main_injects_async_policy_only_for_pingti_run(self):
        rollout_args = argparse.Namespace(checkpoint="/tmp/history8.ckpt")
        async_args = argparse.Namespace(
            async_resnet_queue_size=8,
            async_resnet_query_timeout_s=2.0,
            async_resnet_copy_images=False,
            async_resnet_benchmark_steps=0,
            async_resnet_benchmark_warmup=0,
        )
        original_policy = sync_rollout.SO100HPTPolicy
        seen = []

        def fake_run(args):
            self.assertIs(args, rollout_args)
            seen.append(sync_rollout.SO100HPTPolicy)

        with (
            patch.object(
                async_rollout,
                "_split_args",
                return_value=(rollout_args, async_args),
            ),
            patch.object(sync_rollout, "run", side_effect=fake_run),
        ):
            async_rollout.main()

        self.assertEqual(seen, [async_rollout.AsyncResNetPingtiHPTPolicy])
        self.assertIs(sync_rollout.SO100HPTPolicy, original_policy)

    def test_pingti_policy_uses_distinct_diagnostics(self):
        policy_cls = async_rollout.AsyncResNetPingtiHPTPolicy
        self.assertEqual(policy_cls.log_prefix, "[pingti-async-resnet]")
        self.assertEqual(policy_cls.worker_name, "pingti-history-resnet-worker")
        self.assertEqual(
            policy_cls.history_encoder_name,
            "async-resnet-per-observation",
        )


if __name__ == "__main__":
    unittest.main()
