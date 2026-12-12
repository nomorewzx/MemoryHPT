import sys
import unittest
from unittest.mock import patch

import numpy as np

from egomimic.robot import pingti_hpt_joint_receding_rollout as normal_rollout
from egomimic.robot import pingti_hpt_joint_receding_rollout_gamepad as gamepad_rollout
from egomimic.robot import (
    pingti_hpt_joint_receding_rollout_intervention as rollout,
)
from egomimic.robot import (
    pingti_hpt_joint_receding_rollout_so101_dagger as so101_rollout,
)
from egomimic.robot.joint_gamepad import RawGamepadState
from egomimic.robot.so101_dagger import SO101OperatorCommand


def state(*, axes=None, pressed=()) -> RawGamepadState:
    axes = [-0.0, -0.0, -1.0, 0.0, 0.0, -1.0] if axes is None else list(axes)
    buttons = [False] * 8
    for index in pressed:
        buttons[index] = True
    return RawGamepadState(tuple(axes), tuple(buttons), connected=True, name="Fake 8BitDo")


class FakeGamepad:
    samples: list[RawGamepadState] = []

    def __init__(self, **kwargs):
        self.samples = list(type(self).samples)

    def connect(self):
        pass

    def close(self):
        pass

    def poll(self):
        if len(self.samples) > 1:
            return self.samples.pop(0)
        return self.samples[0]

    def description(self):
        current = self.samples[0]
        return {
            "name": current.name,
            "guid": "fake",
            "device_index": 0,
            "num_axes": len(current.axes),
            "num_buttons": len(current.buttons),
        }


class FakePolicy:
    def __init__(self, **kwargs):
        self.expected_raw_camera_keys = {}
        self.requires_wrist_image = False
        self.uses_temporal_history = False
        self.history_horizon = 1
        self.history_stride = 1
        self.history_buffer_horizon = 1
        self.history_actions_enabled = False
        self.history_encoder_name = "none"

    def expects_raw_state_key(self, key):
        return False

    def reset_history(self):
        pass

    def predict(self, *args, **kwargs):
        return np.tile(np.array([90, 90, 90, 90, 90, 90], dtype=np.float64), (30, 1))


class FakeSource:
    def __init__(self, args):
        self.connected = False

    def connect(self, calibrate=False):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def observe(self):
        return {
            "image": np.zeros((4, 4, 3), dtype=np.uint8),
            "wrist_image": np.zeros((4, 4, 3), dtype=np.uint8),
            "q": np.zeros(5, dtype=np.float64),
            "gripper": 50.0,
            "load": np.zeros(6, dtype=np.float64),
        }


class FakeSO101Source:
    samples: list[np.ndarray] = []
    applied: list[tuple[np.ndarray, bool]] = []

    def __init__(self, **kwargs):
        self.samples = [np.asarray(value, dtype=np.float64) for value in type(self).samples]
        type(self).applied = []
        self.torque_enabled = False
        self.operating_modes = {name: 0 for name in range(6)}

    def connect(self):
        self.torque_enabled = True
        return self.samples[0].copy()

    def disconnect(self):
        pass

    def limits(self):
        return (
            np.asarray([-98, -98, -98, -98, -98, 2], dtype=np.float64),
            np.asarray([98, 98, 98, 98, 98, 98], dtype=np.float64),
        )

    def read(self):
        if len(self.samples) > 1:
            return self.samples.pop(0).copy()
        return self.samples[0].copy()

    def apply(self, target, *, torque_enabled):
        target = np.asarray(target, dtype=np.float64)
        self.torque_enabled = bool(torque_enabled)
        type(self).applied.append((target.copy(), self.torque_enabled))
        return {
            "dry_run": True,
            "goal": target.tolist(),
            "goal_clipped": False,
            "torque_enabled": self.torque_enabled,
        }


class FakeKeyboard:
    samples: list[SO101OperatorCommand] = []

    def __init__(self):
        self.samples = list(type(self).samples)

    def connect(self):
        pass

    def close(self):
        pass

    def poll(self):
        if len(self.samples) > 1:
            return self.samples.pop(0)
        return self.samples[0]


class FakeLogger:
    records: list[dict] = []

    def __init__(self, path):
        type(self).records = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        pass

    def write(self, record):
        type(self).records.append(dict(record))


class FakeVideoRecorder:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        pass

    def enqueue(self, step, top, wrist):
        return {"top": False, "wrist": False}

    def summary(self):
        return {}


class FakeRateLoop:
    def __init__(self, *, max_iterations, **kwargs):
        self.max_iterations = max_iterations

    def __enter__(self):
        return iter(range(self.max_iterations))

    def __exit__(self, exc_type, exc, tb):
        pass


class PingtiGamepadTakeoverIntegrationTest(unittest.TestCase):
    def test_normal_and_gamepad_entry_points_are_operationally_separate(self):
        normal_argv = ["normal.py", "--checkpoint", "/tmp/fake.ckpt", "--gamepad"]
        with patch.object(sys, "argv", normal_argv), self.assertRaises(SystemExit):
            normal_rollout.parse_args()

        gamepad_argv = ["gamepad.py", "--checkpoint", "/tmp/fake.ckpt"]
        with patch.object(sys, "argv", gamepad_argv):
            args = gamepad_rollout.parse_args()
        self.assertTrue(args.gamepad)
        self.assertEqual(args.gamepad_joint_speed, [5.3, 15.8, 13.2, 15.8, 10.5])
        self.assertEqual(args.gamepad_gripper_speed, 5.0)

        so101_argv = [
            "so101.py",
            "--checkpoint",
            "/tmp/fake.ckpt",
            "--so101-calibration-file",
            "/tmp/fake_so101.json",
        ]
        with patch.object(sys, "argv", so101_argv):
            so101_args = so101_rollout.parse_args()
        self.assertTrue(so101_args.so101_dagger)
        self.assertFalse(so101_args.gamepad)
        self.assertTrue(so101_args.record_dagger_zarr)

    def test_deadman_pressed_during_inference_discards_policy_chunk(self):
        neutral = state()
        resume = state(pressed=(7,))
        takeover_axes = [0.8, 0.0, 1.0, 0.0, 0.0, -1.0]
        takeover = state(axes=takeover_axes)
        FakeGamepad.samples = [neutral, neutral, resume, takeover, neutral]

        argv = [
            "pingti_rollout.py",
            "--checkpoint",
            "/tmp/fake.ckpt",
            "--dry-run",
            "--no-log",
            "--warmup-iters",
            "0",
            "--max-steps",
            "3",
            "--print-every",
            "1000",
        ]
        with patch.object(sys, "argv", argv):
            args = rollout.parse_args(gamepad_entrypoint=True)

        with (
            patch.object(rollout, "SO100HPTPolicy", FakePolicy),
            patch.object(rollout, "LivePingtiSource", FakeSource),
            patch.object(rollout, "PygameGamepad", FakeGamepad),
            patch.object(rollout, "JsonlLogger", FakeLogger),
            patch.object(rollout, "AsyncDualVideoRecorder", FakeVideoRecorder),
            patch.object(rollout, "RateLoop", FakeRateLoop),
            patch.object(rollout, "rollout_start_record", return_value={"event": "start"}),
        ):
            rollout.run(args)

        steps = [record for record in FakeLogger.records if "control_mode" in record]
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0]["control_mode"], "hold")
        self.assertEqual(steps[1]["control_mode"], "takeover")
        self.assertTrue(steps[1]["query"])
        self.assertTrue(steps[1]["query_discarded_by_gamepad"])
        self.assertTrue(steps[1]["policy_queue_invalidated"])
        self.assertIn("takeover_start", steps[1]["gamepad_events"])
        self.assertIsNone(steps[1]["policy_target_joint_pos"])
        self.assertLess(steps[1]["target_joint_pos"][0], 5.0)
        self.assertEqual(steps[2]["control_mode"], "hold")
        self.assertIn("takeover_end_hold", steps[2]["gamepad_events"])

    def test_so101_deadman_aligns_then_uses_six_linked_joint_deltas(self):
        FakeKeyboard.samples = [
            SO101OperatorCommand(),
            SO101OperatorCommand(resume=True, key_events=("policy_key",)),
            SO101OperatorCommand(
                takeover=True,
                key_events=("takeover_key",),
            ),
            SO101OperatorCommand(
                takeover=True,
                confirm_takeover=True,
                key_events=("confirm_takeover_key",),
            ),
            SO101OperatorCommand(takeover=True),
            SO101OperatorCommand(hold=True, key_events=("hold_key",)),
        ]
        aligned = np.asarray([0, 0, 0, 0, 0, 50], dtype=np.float64)
        moved = np.asarray([1, 2, 3, 4, 5, 56], dtype=np.float64)
        FakeSO101Source.samples = [aligned, aligned, aligned, aligned, moved, moved]

        argv = [
            "pingti_so101_rollout.py",
            "--checkpoint",
            "/tmp/fake.ckpt",
            "--so101-calibration-file",
            "/tmp/fake_so101.json",
            "--so101-align-stable-steps",
            "1",
            "--no-record-dagger-zarr",
            "--dry-run",
            "--no-log",
            "--warmup-iters",
            "0",
            "--max-steps",
            "5",
            "--print-every",
            "1000",
        ]
        with patch.object(sys, "argv", argv):
            args = rollout.parse_args(so101_dagger_entrypoint=True)

        with (
            patch.object(rollout, "SO100HPTPolicy", FakePolicy),
            patch.object(rollout, "LivePingtiSource", FakeSource),
            patch.object(rollout, "TerminalKeyboard", FakeKeyboard),
            patch.object(rollout, "SO101TemporaryLeader", FakeSO101Source),
            patch.object(rollout, "JsonlLogger", FakeLogger),
            patch.object(rollout, "AsyncDualVideoRecorder", FakeVideoRecorder),
            patch.object(rollout, "RateLoop", FakeRateLoop),
            patch.object(rollout, "rollout_start_record", return_value={"event": "start"}),
        ):
            rollout.run(args)

        steps = [record for record in FakeLogger.records if "control_mode" in record]
        self.assertEqual(
            [row["control_mode"] for row in steps],
            ["hold", "ready", "takeover", "takeover", "hold"],
        )
        self.assertTrue(steps[1]["query_discarded_by_operator"])
        self.assertIn("so101_alignment_ready", steps[1]["so101_dagger_events"])
        self.assertTrue(steps[1]["so101_torque_enabled"])
        self.assertIn("takeover_start", steps[2]["so101_dagger_events"])
        self.assertFalse(steps[2]["so101_torque_enabled"])
        np.testing.assert_allclose(
            steps[3]["target_joint_pos"], [1, 2, 3, 4, 5, 56]
        )
        self.assertTrue(steps[3]["intervention_mask"])
        self.assertIn("takeover_end_hold", steps[4]["so101_dagger_events"])
        self.assertTrue(steps[4]["so101_torque_enabled"])


if __name__ == "__main__":
    unittest.main()
