"""Small Placo forward-kinematics adapter used by offline evaluations."""

from __future__ import annotations

import numpy as np


class RobotForwardKinematics:
    """Compute an end-effector transform from degree-valued robot joints."""

    def __init__(
        self,
        urdf_path: str,
        target_frame_name: str,
        joint_names: list[str],
    ) -> None:
        try:
            import placo
        except ModuleNotFoundError as error:  # pragma: no cover - environment error
            raise ImportError(
                "Offline kinematic evaluation requires the 'placo' package"
            ) from error
        self.robot = placo.RobotWrapper(urdf_path)
        self.target_frame_name = str(target_frame_name)
        self.joint_names = list(joint_names)
        available = set(self.robot.joint_names())
        missing = [name for name in self.joint_names if name not in available]
        if missing:
            raise ValueError(f"URDF is missing requested joints: {missing}")

    def forward_kinematics(self, joint_pos_deg: np.ndarray) -> np.ndarray:
        joint_pos_deg = np.asarray(joint_pos_deg, dtype=np.float64).reshape(-1)
        if len(joint_pos_deg) < len(self.joint_names):
            raise ValueError(
                f"Need {len(self.joint_names)} joints, got {len(joint_pos_deg)}"
            )
        for name, value in zip(
            self.joint_names,
            np.deg2rad(joint_pos_deg[: len(self.joint_names)]),
        ):
            self.robot.set_joint(name, float(value))
        self.robot.update_kinematics()
        return np.asarray(
            self.robot.get_T_world_frame(self.target_frame_name),
            dtype=np.float64,
        )
