import tempfile
import unittest
from pathlib import Path

import numpy as np

from egomimic.robot.joint_gamepad import (
    ControlMode,
    FreezeAndCorrectController,
    GamepadMapper,
    GamepadMapping,
    JointGamepadCommand,
    RawGamepadState,
)


def command(
    *,
    deadman: bool = False,
    resume: bool = False,
    abort: bool = False,
    connected: bool = True,
    joint_velocity: np.ndarray | None = None,
    gripper_velocity: float = 0.0,
    speed_scale: float = 1.0,
) -> JointGamepadCommand:
    return JointGamepadCommand(
        joint_velocity=(
            np.zeros(5, dtype=np.float64)
            if joint_velocity is None
            else np.asarray(joint_velocity, dtype=np.float64)
        ),
        gripper_velocity=gripper_velocity,
        deadman=deadman,
        resume=resume,
        abort=abort,
        speed_scale=speed_scale,
        connected=connected,
        raw_state=RawGamepadState((), (), connected=connected),
    )


class GamepadMappingTest(unittest.TestCase):
    def test_default_mapping_maps_four_axes_and_buttons(self) -> None:
        mapping = GamepadMapping.default_8bitdo_ultimate_2c_xinput()
        mapper = GamepadMapper(mapping)
        buttons = [False] * 8
        buttons[0] = True  # close gripper
        buttons[5] = True  # J5 positive
        state = RawGamepadState(
            axes=(0.5, -0.5, 1.0, 0.25, -0.25, -1.0),
            buttons=tuple(buttons),
        )

        mapped = mapper.map(state)

        self.assertTrue(mapped.deadman)
        self.assertEqual(mapped.joint_velocity[4], 1.0)
        self.assertEqual(mapped.gripper_velocity, 1.0)
        self.assertAlmostEqual(mapped.speed_scale, mapping.minimum_speed_scale)
        self.assertGreater(mapped.joint_velocity[0], 0.0)
        self.assertGreater(mapped.joint_velocity[1], 0.0)
        self.assertGreater(mapped.joint_velocity[2], 0.0)
        self.assertGreater(mapped.joint_velocity[3], 0.0)

    def test_deadzone_removes_center_drift(self) -> None:
        mapping = GamepadMapping.default_8bitdo_ultimate_2c_xinput()
        state = RawGamepadState(
            axes=(0.05, -0.05, -1.0, 0.02, -0.08, -1.0),
            buttons=(False,) * 8,
        )
        mapped = GamepadMapper(mapping).map(state)
        np.testing.assert_array_equal(mapped.joint_velocity, np.zeros(5))

    def test_mapping_json_round_trip(self) -> None:
        expected = GamepadMapping.default_8bitdo_ultimate_2c_xinput()
        with tempfile.TemporaryDirectory() as directory:
            path = expected.save(Path(directory) / "mapping.json")
            actual = GamepadMapping.load(path)
        self.assertEqual(actual, expected)


class FreezeAndCorrectControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.current = np.array([10, 20, 30, 40, 50, 60], dtype=np.float64)
        self.controller = FreezeAndCorrectController(
            joint_speed=np.array([10, 20, 30, 40, 50], dtype=np.float64),
            gripper_speed=30.0,
            start_mode=ControlMode.HOLD,
            nominal_frequency=10.0,
            max_dt=0.2,
        )

    def test_starts_in_hold_and_requires_resume_edge(self) -> None:
        hold = self.controller.update(command(), self.current, now=1.0)
        self.assertEqual(hold.mode, ControlMode.HOLD)
        np.testing.assert_array_equal(hold.target, self.current)

        resumed = self.controller.update(command(resume=True), self.current, now=1.1)
        self.assertEqual(resumed.mode, ControlMode.POLICY)
        self.assertTrue(resumed.force_policy_query)
        self.assertTrue(resumed.invalidate_policy)
        self.assertEqual(resumed.event, "policy_resume")

    def test_deadman_cancels_policy_and_integrates_manual_velocity(self) -> None:
        self.controller.update(command(resume=True), self.current, now=1.0)
        velocity = np.array([1.0, -0.5, 0.0, 0.25, -1.0])
        takeover = self.controller.update(
            command(
                deadman=True,
                joint_velocity=velocity,
                gripper_velocity=-1.0,
                speed_scale=0.5,
            ),
            self.current,
            now=1.1,
        )
        self.assertEqual(takeover.mode, ControlMode.TAKEOVER)
        self.assertTrue(takeover.invalidate_policy)
        expected = self.current.copy()
        expected[:5] += velocity * np.array([10, 20, 30, 40, 50]) * 0.5 * 0.1
        expected[5] -= 30.0 * 0.5 * 0.1
        np.testing.assert_allclose(takeover.target, expected)

    def test_deadman_release_enters_hold_instead_of_policy(self) -> None:
        self.controller.update(command(deadman=True), self.current, now=1.0)
        released = self.controller.update(command(), self.current + 1.0, now=1.1)
        self.assertEqual(released.mode, ControlMode.HOLD)
        self.assertEqual(released.event, "takeover_end_hold")
        self.assertTrue(released.invalidate_policy)
        np.testing.assert_array_equal(released.target, self.current + 1.0)

    def test_acknowledge_prevents_manual_target_windup(self) -> None:
        self.controller.update(
            command(deadman=True, joint_velocity=np.ones(5)),
            self.current,
            now=1.0,
        )
        clipped = self.current + 0.25
        self.controller.acknowledge_executed(clipped)
        next_target = self.controller.update(command(deadman=True), clipped, now=1.1)
        np.testing.assert_array_equal(next_target.target, clipped)

    def test_abort_and_disconnect_request_hold_then_stop(self) -> None:
        aborted = self.controller.update(command(abort=True), self.current, now=1.0)
        self.assertEqual(aborted.mode, ControlMode.HOLD)
        self.assertTrue(aborted.stop_rollout)
        self.assertEqual(aborted.event, "abort")

        disconnected = self.controller.update(
            command(connected=False), self.current, now=1.1
        )
        self.assertTrue(disconnected.stop_rollout)
        self.assertEqual(disconnected.event, "gamepad_disconnected")


if __name__ == "__main__":
    unittest.main()
