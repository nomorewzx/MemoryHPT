from __future__ import annotations

import os
import pty
import unittest

import numpy as np

from egomimic.robot.so101_dagger import (
    SO101DaggerController,
    SO101DaggerMode,
    SO101OperatorCommand,
    TerminalKeyboard,
)


def command(
    *,
    takeover: bool = False,
    confirm_takeover: bool = False,
    hold: bool = False,
    resume: bool = False,
    abort: bool = False,
    connected: bool = True,
) -> SO101OperatorCommand:
    return SO101OperatorCommand(
        takeover=takeover,
        confirm_takeover=confirm_takeover,
        hold=hold,
        resume=resume,
        abort=abort,
        connected=connected,
    )


class SO101DaggerControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pingti = np.asarray([10, 20, 30, 40, 50, 60], dtype=np.float64)
        self.so101 = np.asarray([0, 0, 0, 0, 0, 50], dtype=np.float64)
        self.controller = SO101DaggerController(
            alignment_speed=np.full(6, 10.0),
            alignment_tolerance=np.full(6, 1.0),
            alignment_stable_steps=2,
            alignment_timeout_s=5.0,
            nominal_frequency=10.0,
            max_dt=0.2,
            start_mode=SO101DaggerMode.HOLD,
        )

    def test_hold_keyboard_align_takeover_release_resume(self) -> None:
        hold = self.controller.update(command(), self.pingti, self.so101, now=1.0)
        self.assertEqual(hold.mode, SO101DaggerMode.HOLD)
        self.assertTrue(hold.so101_torque_enabled)
        np.testing.assert_array_equal(hold.target, self.pingti)

        aligning = self.controller.update(
            command(takeover=True),
            self.pingti,
            self.so101,
            now=1.1,
        )
        self.assertEqual(aligning.mode, SO101DaggerMode.ALIGNING)
        self.assertEqual(aligning.event, "so101_alignment_start")
        self.assertTrue(aligning.invalidate_policy)
        self.assertTrue(aligning.so101_torque_enabled)
        np.testing.assert_allclose(
            aligning.so101_target, self.so101 + np.ones(6), atol=1e-8
        )

        almost_aligned = self.pingti + 0.25
        stable_1 = self.controller.update(
            command(takeover=True, confirm_takeover=True),
            self.pingti,
            almost_aligned,
            now=1.2,
        )
        self.assertEqual(stable_1.mode, SO101DaggerMode.ALIGNING)
        ready = self.controller.update(
            command(takeover=True), self.pingti, almost_aligned, now=1.3
        )
        self.assertEqual(ready.mode, SO101DaggerMode.READY)
        self.assertEqual(ready.event, "so101_alignment_ready")
        self.assertTrue(ready.so101_torque_enabled)
        np.testing.assert_array_equal(ready.target, self.pingti)

        waiting = self.controller.update(
            command(takeover=True), self.pingti, almost_aligned, now=1.4
        )
        self.assertEqual(waiting.mode, SO101DaggerMode.READY)
        self.assertTrue(waiting.so101_torque_enabled)

        confirmed = self.controller.update(
            command(takeover=True, confirm_takeover=True),
            self.pingti,
            almost_aligned,
            now=1.5,
        )
        self.assertEqual(confirmed.mode, SO101DaggerMode.TAKEOVER)
        self.assertEqual(confirmed.event, "takeover_start")
        self.assertFalse(confirmed.so101_torque_enabled)

        moved = almost_aligned + np.asarray([3, -4, 5, -6, 7, -8])
        takeover = self.controller.update(
            command(takeover=True), self.pingti, moved, now=1.6
        )
        self.assertEqual(takeover.mode, SO101DaggerMode.TAKEOVER)
        np.testing.assert_allclose(
            takeover.target,
            self.pingti + np.asarray([3, -4, 5, -6, 7, -8]),
        )

        released_pingti = self.pingti + 1.0
        released = self.controller.update(
            command(hold=True), released_pingti, moved, now=1.7
        )
        self.assertEqual(released.mode, SO101DaggerMode.HOLD)
        self.assertEqual(released.event, "takeover_end_hold")
        self.assertTrue(released.so101_torque_enabled)
        np.testing.assert_array_equal(released.target, released_pingti)
        np.testing.assert_array_equal(released.so101_target, moved)

        resumed = self.controller.update(
            command(resume=True), released_pingti, moved, now=1.8
        )
        self.assertEqual(resumed.mode, SO101DaggerMode.POLICY)
        self.assertTrue(resumed.force_policy_query)
        self.assertIsNone(resumed.target)

    def test_wrist_roll_uses_short_anchored_delta(self) -> None:
        controller = SO101DaggerController(
            alignment_speed=np.full(6, 10.0),
            alignment_tolerance=np.full(6, 2.0),
            alignment_stable_steps=1,
            start_mode=SO101DaggerMode.HOLD,
            use_degrees=False,
        )
        pingti = np.asarray([0, 0, 0, 0, 99, 50], dtype=np.float64)
        so101_anchor = np.asarray([0, 0, 0, 0, 99, 50], dtype=np.float64)
        ready = controller.update(
            command(takeover=True),
            pingti,
            so101_anchor,
            now=1.0,
        )
        self.assertEqual(ready.mode, SO101DaggerMode.READY)
        confirmed = controller.update(
            command(takeover=True, confirm_takeover=True),
            pingti,
            so101_anchor,
            now=1.1,
        )
        self.assertEqual(confirmed.mode, SO101DaggerMode.TAKEOVER)

        wrapped = so101_anchor.copy()
        wrapped[4] = -98.0
        moved = controller.update(command(takeover=True), pingti, wrapped, now=1.2)
        self.assertAlmostEqual(moved.human_delta[4], 3.0)
        self.assertAlmostEqual(moved.target[4], 102.0)

    def test_align_only_never_disables_so101_torque(self) -> None:
        controller = SO101DaggerController(
            alignment_stable_steps=1,
            start_mode=SO101DaggerMode.HOLD,
            align_only=True,
        )
        aligned = self.pingti.copy()
        completed = controller.update(
            command(takeover=True), self.pingti, aligned, now=1.0
        )
        self.assertEqual(completed.mode, SO101DaggerMode.HOLD)
        self.assertEqual(completed.event, "so101_alignment_complete_hold")
        self.assertTrue(completed.so101_torque_enabled)

        still_holding = controller.update(
            command(takeover=True), self.pingti, aligned, now=1.1
        )
        self.assertEqual(still_holding.mode, SO101DaggerMode.HOLD)
        self.assertIsNone(still_holding.event)

    def test_ready_waits_with_torque_and_hold_cancels(self) -> None:
        controller = SO101DaggerController(
            alignment_stable_steps=1,
            start_mode=SO101DaggerMode.HOLD,
        )
        ready = controller.update(
            command(takeover=True), self.pingti, self.pingti, now=1.0
        )
        self.assertEqual(ready.mode, SO101DaggerMode.READY)
        self.assertTrue(ready.so101_torque_enabled)

        cancelled = controller.update(
            command(hold=True), self.pingti, self.pingti, now=1.1
        )
        self.assertEqual(cancelled.mode, SO101DaggerMode.HOLD)
        self.assertEqual(cancelled.event, "so101_ready_cancelled_hold")
        self.assertTrue(cancelled.so101_torque_enabled)

    def test_alignment_command_accumulates_when_observation_is_stalled(self) -> None:
        controller = SO101DaggerController(
            alignment_speed=np.full(6, 10.0),
            alignment_tolerance=np.full(6, 0.1),
            nominal_frequency=10.0,
            max_dt=0.2,
            start_mode=SO101DaggerMode.HOLD,
        )
        goal = np.full(6, 10.0, dtype=np.float64)
        stalled = np.zeros(6, dtype=np.float64)

        first = controller.update(
            command(takeover=True), goal, stalled, now=1.0
        )
        second = controller.update(
            command(takeover=True), goal, stalled, now=1.1
        )

        np.testing.assert_allclose(first.so101_target, np.full(6, 1.0))
        np.testing.assert_allclose(second.so101_target, np.full(6, 2.0))
        self.assertEqual(second.mode, SO101DaggerMode.ALIGNING)

    def test_alignment_cancel_and_timeout_are_safe(self) -> None:
        self.controller.update(
            command(takeover=True), self.pingti, self.so101, now=1.0
        )
        cancelled = self.controller.update(
            command(hold=True), self.pingti, self.so101 + 0.5, now=1.1
        )
        self.assertEqual(cancelled.mode, SO101DaggerMode.HOLD)
        self.assertEqual(cancelled.event, "so101_alignment_cancelled_hold")
        self.assertTrue(cancelled.so101_torque_enabled)

        self.controller.update(
            command(takeover=True), self.pingti, self.so101, now=2.0
        )
        timed_out = self.controller.update(
            command(takeover=True), self.pingti, self.so101, now=7.1
        )
        self.assertEqual(timed_out.mode, SO101DaggerMode.HOLD)
        self.assertEqual(timed_out.event, "so101_alignment_timeout")
        self.assertTrue(timed_out.stop_rollout)

    def test_abort_and_disconnect_hold_both_arms_and_stop(self) -> None:
        aborted = self.controller.update(
            command(abort=True), self.pingti, self.so101, now=1.0
        )
        self.assertEqual(aborted.mode, SO101DaggerMode.HOLD)
        self.assertTrue(aborted.stop_rollout)
        self.assertEqual(aborted.event, "abort")
        np.testing.assert_array_equal(aborted.target, self.pingti)
        np.testing.assert_array_equal(aborted.so101_target, self.so101)

        disconnected = self.controller.update(
            command(connected=False), self.pingti, self.so101, now=1.1
        )
        self.assertTrue(disconnected.stop_rollout)
        self.assertEqual(disconnected.event, "keyboard_disconnected")


class TerminalKeyboardTest(unittest.TestCase):
    def test_takeover_is_latched_and_hold_releases_it(self) -> None:
        master_fd, slave_fd = pty.openpty()
        stream = os.fdopen(slave_fd, "rb", buffering=0)
        keyboard = TerminalKeyboard(stream)
        try:
            keyboard.connect()

            os.write(master_fd, b"t")
            takeover = keyboard.poll()
            self.assertTrue(takeover.takeover)
            self.assertFalse(takeover.confirm_takeover)
            self.assertEqual(takeover.key_events, ("takeover_key",))
            latched = keyboard.poll()
            self.assertTrue(latched.takeover)
            self.assertFalse(latched.confirm_takeover)

            os.write(master_fd, b"\n")
            confirmation = keyboard.poll()
            self.assertTrue(confirmation.takeover)
            self.assertTrue(confirmation.confirm_takeover)
            self.assertEqual(
                confirmation.key_events, ("confirm_takeover_key",)
            )

            os.write(master_fd, b"h")
            hold = keyboard.poll()
            self.assertFalse(hold.takeover)
            self.assertTrue(hold.hold)

            os.write(master_fd, b"pq")
            finish = keyboard.poll()
            self.assertTrue(finish.resume)
            self.assertTrue(finish.abort)
            self.assertFalse(finish.takeover)
        finally:
            keyboard.close()
            stream.close()
            os.close(master_fd)


if __name__ == "__main__":
    unittest.main()
