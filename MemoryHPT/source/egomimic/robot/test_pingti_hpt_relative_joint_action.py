import numpy as np

from egomimic.robot.pingti_hpt_joint_receding_rollout import (
    decode_joint_chunk_for_execution,
)
from egomimic.robot.so100_hpt_receding_rollout import (
    ACTION_REPRESENTATION_JOINT,
    ACTION_REPRESENTATION_JOINT_QUERY_DELTA,
)


def test_query_relative_chunk_uses_one_anchor_and_keeps_gripper_absolute() -> None:
    anchor = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 6.0])
    relative = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0, 7.0],
            [2.0, 4.0, 6.0, 8.0, 10.0, 8.0],
        ]
    )

    absolute = decode_joint_chunk_for_execution(
        relative,
        anchor,
        ACTION_REPRESENTATION_JOINT_QUERY_DELTA,
    )

    np.testing.assert_allclose(
        absolute,
        np.array(
            [
                [11.0, 22.0, 33.0, 44.0, 55.0, 7.0],
                [12.0, 24.0, 36.0, 48.0, 60.0, 8.0],
            ]
        ),
    )


def test_absolute_joint_chunk_is_not_modified() -> None:
    anchor = np.arange(6, dtype=np.float64)
    chunk = np.arange(12, dtype=np.float64).reshape(2, 6)

    decoded = decode_joint_chunk_for_execution(
        chunk,
        anchor,
        ACTION_REPRESENTATION_JOINT,
    )

    np.testing.assert_array_equal(decoded, chunk)
    assert decoded is not chunk
