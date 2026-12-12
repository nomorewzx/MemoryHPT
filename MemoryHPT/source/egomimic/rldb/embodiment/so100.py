from __future__ import annotations

from typing import Literal

from egomimic.rldb.embodiment.embodiment import Embodiment
from egomimic.rldb.zarr.action_chunk_transforms import (
    Transform,
    build_so100_singlearm_joint_transform_list,
    build_so100_singlearm_transform_list,
)


class So100SingleArm(Embodiment):
    """SO100 right-arm dataset with fixed-camera EE state and command actions."""

    VIZ_INTRINSICS_KEY = "base"
    ACTION_HORIZON_REAL = 30
    ACTION_CHUNK_LENGTH = 100
    ACTION_STRIDE = 1

    @classmethod
    def get_transform_list(
        cls,
        mode: Literal[
            "camera_frame_ypr",
            "camera_frame_ypr_force",
            "base_frame_ypr",
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        ] = "camera_frame_ypr",
        chunk_length: int | None = None,
        stride: int | None = None,
        include_action_history: bool = False,
        relative_joint_actions: bool = False,
    ) -> list[Transform]:
        if mode not in {
            "camera_frame_ypr",
            "camera_frame_ypr_force",
            "base_frame_ypr",
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        }:
            raise ValueError(
                f"Unsupported SO100 transform mode '{mode}'. "
                "Expected 'camera_frame_ypr', 'camera_frame_ypr_force', "
                "'base_frame_ypr', 'joint', 'joint_dual_camera', "
                "'joint_load', or 'joint_load_dual_camera'."
            )
        if mode in {
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        }:
            return build_so100_singlearm_joint_transform_list(
                load_raw_key=(
                    "obs_joint_load"
                    if mode in {"joint_load", "joint_load_dual_camera"}
                    else None
                ),
                history_action_raw_key=(
                    "history_cmd_joint_pos" if include_action_history else None
                ),
                relative_joint_actions=relative_joint_actions,
                chunk_length=chunk_length or cls.ACTION_CHUNK_LENGTH,
                stride=stride or cls.ACTION_STRIDE,
            )

        if relative_joint_actions:
            raise ValueError(
                "relative_joint_actions is only supported for joint-space modes"
            )

        obs_raw_key = (
            "obs_ee_pose_base_rotvec"
            if mode == "base_frame_ypr"
            else "obs_ee_pose_cam_rotvec"
        )
        action_raw_key = (
            "cmd_ee_pose_base_rotvec"
            if mode == "base_frame_ypr"
            else "cmd_ee_pose_cam_rotvec"
        )
        return build_so100_singlearm_transform_list(
            obs_raw_key=obs_raw_key,
            action_raw_key=action_raw_key,
            force_proxy_key="observations.state.force_proxy"
            if mode == "camera_frame_ypr_force"
            else None,
            chunk_length=chunk_length or cls.ACTION_CHUNK_LENGTH,
            stride=stride or cls.ACTION_STRIDE,
        )

    @classmethod
    def _get_keymap(
        cls,
        keymap_mode: Literal[
            "camera_frame_ypr",
            "camera_frame_ypr_force",
            "base_frame_ypr",
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        ] = "camera_frame_ypr",
        history_horizon: int = 1,
        history_stride: int = 1,
        include_action_history: bool = False,
        history_modalities: list[str] | tuple[str, ...] | None = None,
    ):
        if history_horizon < 1:
            raise ValueError(
                f"history_horizon must be at least 1, got {history_horizon}"
            )
        if history_stride < 1:
            raise ValueError(
                f"history_stride must be at least 1, got {history_stride}"
            )
        if history_horizon == 1 and history_stride != 1:
            raise ValueError(
                "history_stride only applies when history_horizon > 1"
            )
        if include_action_history and history_horizon == 1:
            raise ValueError(
                "include_action_history requires history_horizon > 1"
            )
        if history_modalities is not None and history_horizon == 1:
            raise ValueError(
                "history_modalities requires history_horizon > 1"
            )
        if keymap_mode not in {
            "camera_frame_ypr",
            "camera_frame_ypr_force",
            "base_frame_ypr",
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        }:
            raise ValueError(
                f"Unsupported SO100 keymap mode '{keymap_mode}'. "
                "Expected 'camera_frame_ypr', 'camera_frame_ypr_force', "
                "'base_frame_ypr', 'joint', 'joint_dual_camera', "
                "'joint_load', or 'joint_load_dual_camera'."
            )
        keymap = {
            cls.VIZ_IMAGE_KEY: {
                "key_type": "camera_keys",
                "zarr_key": "images.front_1",
            },
        }
        if keymap_mode in {"joint_dual_camera", "joint_load_dual_camera"}:
            keymap["observations.images.front_img_2"] = {
                "key_type": "camera_keys",
                "zarr_key": "images.front_2",
            }
        if keymap_mode in {
            "joint",
            "joint_dual_camera",
            "joint_load",
            "joint_load_dual_camera",
        }:
            keymap.update(
                {
                    "obs_joint_pos": {
                        "key_type": "proprio_keys",
                        "zarr_key": "obs_joint_pos",
                    },
                    "cmd_joint_pos": {
                        "key_type": "action_keys",
                        "zarr_key": "cmd_joint_pos",
                        "horizon": cls.ACTION_HORIZON_REAL,
                    },
                }
            )
            if keymap_mode in {"joint_load", "joint_load_dual_camera"}:
                keymap["obs_joint_load"] = {
                    "key_type": "proprio_keys",
                    "zarr_key": "obs_joint_load",
                }

            if history_horizon > 1:
                observation_keys_by_modality = {
                    "camera": [cls.VIZ_IMAGE_KEY],
                    "joint_pos": ["obs_joint_pos"],
                }
                if keymap_mode in {"joint_dual_camera", "joint_load_dual_camera"}:
                    observation_keys_by_modality["camera"].append(
                        "observations.images.front_img_2"
                    )
                if keymap_mode in {"joint_load", "joint_load_dual_camera"}:
                    observation_keys_by_modality["joint_load"] = [
                        "obs_joint_load"
                    ]

                available_modalities = set(observation_keys_by_modality)
                selected_modalities = (
                    available_modalities
                    if history_modalities is None
                    else set(history_modalities)
                )
                unknown_modalities = selected_modalities - available_modalities
                if unknown_modalities:
                    raise ValueError(
                        "Unsupported history modalities for "
                        f"mode={keymap_mode!r}: {sorted(unknown_modalities)}. "
                        f"Available: {sorted(available_modalities)}"
                    )
                if not selected_modalities:
                    raise ValueError(
                        "history_modalities must select at least one modality"
                    )

                observation_keys = [
                    key
                    for modality in observation_keys_by_modality
                    if modality in selected_modalities
                    for key in observation_keys_by_modality[modality]
                ]

                for key in observation_keys:
                    keymap[key].update(
                        {
                            "past_horizon": history_horizon,
                            "past_stride": history_stride,
                            "pad_mode": "repeat_first",
                            "mask_key": "history_pad_mask",
                        }
                    )

                if include_action_history:
                    keymap["history_cmd_joint_pos"] = {
                        "key_type": "history_action_keys",
                        "zarr_key": "cmd_joint_pos",
                        "past_horizon": history_horizon,
                        "past_stride": history_stride,
                        # At decision time t, only commands through t - 1 are
                        # part of the causal history.
                        "offset": -1,
                        "pad_mode": "zeros",
                        "mask_key": "history_action_pad_mask",
                    }
            return keymap

        obs_zarr_key = (
            "obs_ee_pose_base_rotvec"
            if keymap_mode == "base_frame_ypr"
            else "obs_ee_pose_cam_rotvec"
        )
        action_zarr_key = (
            "cmd_ee_pose_base_rotvec"
            if keymap_mode == "base_frame_ypr"
            else "cmd_ee_pose_cam_rotvec"
        )
        keymap.update(
            {
                obs_zarr_key: {
                    "key_type": "proprio_keys",
                    "zarr_key": obs_zarr_key,
                },
                action_zarr_key: {
                    "key_type": "action_keys",
                    "zarr_key": action_zarr_key,
                    "horizon": cls.ACTION_HORIZON_REAL,
                },
            }
        )
        if keymap_mode == "camera_frame_ypr_force":
            keymap["observations.state.force_proxy"] = {
                "key_type": "proprio_keys",
                "zarr_key": "observations.state.force_proxy",
            }
        return keymap
