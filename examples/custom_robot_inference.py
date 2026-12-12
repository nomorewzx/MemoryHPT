"""Reference integration loop; implement RobotAdapter using your robot SDK.

This synchronous example uses raw-image inference and executes a chunk prefix
at the training action rate. Robot-specific resampling, IK, command limits and
watchdogs belong in the adapter. See docs/custom_robot_inference.md.
"""

import time
from typing import Protocol

import numpy as np

from egomimic.inference import MemoryHPTPolicy, ObservationHistory


class RobotAdapter(Protocol):
    def connect(self) -> None: ...

    def observe(self) -> dict[str, np.ndarray]:
        """Single-tick CHW RGB floats and unnormalized state, in training units."""
        ...

    def decode_actions(
        self, actions: np.ndarray, query_observation: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Convert model actions to driver commands using the query-time anchor."""
        ...

    def send_action(self, command: np.ndarray) -> None:
        """Validate against fresh state and apply the robot's execution limits."""
        ...

    def close(self) -> None:
        """Stop execution and release resources using the robot's shutdown policy."""
        ...


def run(
    policy: MemoryHPTPolicy,
    robot: RobotAdapter,
    *,
    control_hz: float,
    execute_steps: int,
    max_steps: int,
    dry_run: bool = True,
) -> None:
    """Example for checkpoints with camera/state history and no action history.

    The model horizon is expressed at the training action rate. Choose matching
    observation/action rates; adapt this loop explicitly if resampling is needed.
    """
    if not np.isfinite(control_hz) or control_hz <= 0 or max_steps < 1:
        raise ValueError("control_hz and max_steps must be positive")
    if not 1 <= execute_steps <= policy.action_shape[0]:
        raise ValueError("execute_steps must fit within the predicted action horizon")
    history_actions = getattr(policy.model, "history_action_keys", {}).get(
        policy.embodiment_id, []
    )
    if history_actions:
        raise ValueError(
            "This example requires camera/state-only history; supply executed-action history separately"
        )
    history = ObservationHistory(
        policy.history_horizon, policy.temporal_keys, policy.history_stride
    )
    try:
        robot.connect()
        for step in range(max_steps):
            started = time.monotonic()
            # Snapshot before inference: SDKs can reuse buffers while it runs.
            observation = {
                key: np.asarray(value).copy() for key, value in robot.observe().items()
            }
            history.append(observation)
            if step % execute_steps == 0:
                sample = history.sample()
                if not policy.mask_keys:
                    sample.pop("history_pad_mask")
                actions = policy.predict(sample)
                anchor = {key: value.copy() for key, value in observation.items()}
                commands = np.asarray(robot.decode_actions(actions, anchor))
                if (
                    commands.ndim != 2
                    or len(commands) < execute_steps
                    or not np.isfinite(commands).all()
                ):
                    raise ValueError(
                        "Adapter must return a finite [steps, command_dim] chunk"
                    )
            if not dry_run:
                robot.send_action(commands[step % execute_steps].copy())
            time.sleep(max(0.0, 1.0 / control_hz - (time.monotonic() - started)))
    finally:
        robot.close()
