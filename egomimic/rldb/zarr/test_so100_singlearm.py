from pathlib import Path

import cv2
import numpy as np
import torch
import zarr

from egomimic.rldb.embodiment.embodiment import get_embodiment_id
from egomimic.rldb.embodiment.so100 import So100SingleArm
from egomimic.rldb.filters import DatasetFilter
from egomimic.rldb.zarr.zarr_dataset_multi import LocalEpisodeResolver, MultiDataset


def _encode_jpeg(frame_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame_bgr)
    assert ok
    return encoded.tobytes()


def _write_so100_zarr(root: Path) -> Path:
    episode_path = root / "so100_episode_000000.zarr"
    store = zarr.open_group(str(episode_path), mode="w", zarr_format=2)

    obs = np.array(
        [
            [0.10, 0.00, 0.30, 0.0, 0.0, 0.00, 1.0],
            [0.11, 0.01, 0.31, 0.0, 0.0, 0.05, 2.0],
            [0.12, 0.02, 0.32, 0.0, 0.0, 0.10, 3.0],
            [0.13, 0.03, 0.33, 0.0, 0.0, 0.15, 4.0],
            [0.14, 0.04, 0.34, 0.0, 0.0, 0.20, 5.0],
        ],
        dtype=np.float32,
    )
    cmd = obs + np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.05, 10.0], dtype=np.float32)
    force_proxy = np.arange(5 * 12, dtype=np.float32).reshape(5, 12)
    joint_pos = np.arange(5 * 6, dtype=np.float32).reshape(5, 6) / 10.0
    joint_load = joint_pos + 100.0
    cmd_joint_pos = joint_pos + 10.0
    store.create_dataset("obs_ee_pose_cam_rotvec", shape=obs.shape, data=obs, chunks=(5, 7))
    store.create_dataset("cmd_ee_pose_cam_rotvec", shape=cmd.shape, data=cmd, chunks=(5, 7))
    store.create_dataset(
        "observations.state.force_proxy",
        shape=force_proxy.shape,
        data=force_proxy,
        chunks=(5, 12),
    )
    store.create_dataset(
        "obs_joint_pos",
        shape=joint_pos.shape,
        data=joint_pos,
        chunks=(5, 6),
    )
    store.create_dataset(
        "obs_joint_load",
        shape=joint_load.shape,
        data=joint_load,
        chunks=(5, 6),
    )
    store.create_dataset(
        "cmd_joint_pos",
        shape=cmd_joint_pos.shape,
        data=cmd_joint_pos,
        chunks=(5, 6),
    )

    encoded_values = []
    for idx in range(5):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        frame[..., 0] = idx * 20
        frame[..., 1] = 40
        encoded_values.append(_encode_jpeg(frame))
    encoded = np.asarray(encoded_values, dtype=f"S{max(len(item) for item in encoded_values)}")
    store.create_dataset(
        "images.front_1",
        shape=(5,),
        chunks=(1,),
        dtype=encoded.dtype,
    )
    store["images.front_1"][:] = encoded
    store.create_dataset(
        "images.front_2",
        shape=(5,),
        chunks=(1,),
        dtype=encoded.dtype,
    )
    store["images.front_2"][:] = encoded

    store.attrs.update(
        {
            "embodiment": "so100_singlearm",
            "robot_name": "so100_singlearm",
            "total_frames": 5,
            "fps": 30,
            "features": {
                "obs_ee_pose_cam_rotvec": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": ["x", "y", "z", "wx", "wy", "wz", "gripper_pos"],
                },
                "cmd_ee_pose_cam_rotvec": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": ["x", "y", "z", "wx", "wy", "wz", "gripper_pos"],
                },
                "images.front_1": {
                    "dtype": "jpeg",
                    "shape": [12, 16, 3],
                    "names": ["height", "width", "channel"],
                },
                "images.front_2": {
                    "dtype": "jpeg",
                    "shape": [12, 16, 3],
                    "names": ["height", "width", "channel"],
                },
                "obs_joint_pos": {
                    "dtype": "float32",
                    "shape": [6],
                    "names": [f"joint_{idx}" for idx in range(6)],
                },
                "obs_joint_load": {
                    "dtype": "float32",
                    "shape": [6],
                    "names": [f"load_{idx}" for idx in range(6)],
                },
                "cmd_joint_pos": {
                    "dtype": "float32",
                    "shape": [6],
                    "names": [f"joint_{idx}" for idx in range(6)],
                },
                "observations.state.force_proxy": {
                    "dtype": "float32",
                    "shape": [12],
                    "names": [f"force_{idx}" for idx in range(12)],
                },
            },
        }
    )
    return episode_path


def test_so100_zarr_loads_and_emits_future_chunk(tmp_path: Path) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(mode="camera_frame_ypr"),
        transform_list=So100SingleArm.get_transform_list(
            mode="camera_frame_ypr",
            chunk_length=64,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    sample = dataset[0]

    assert tuple(sample["observations.images.front_img_1"].shape) == (3, 12, 16)
    assert tuple(sample["observations.state.ee_pose"].shape) == (7,)
    assert tuple(sample["actions_cartesian"].shape) == (64, 7)
    assert int(sample["embodiment"]) == get_embodiment_id("so100_singlearm")
    assert torch.isfinite(sample["observations.state.ee_pose"]).all()
    assert torch.isfinite(sample["actions_cartesian"]).all()

    np.testing.assert_allclose(
        sample["observations.state.ee_pose"].numpy(),
        np.array([0.10, 0.00, 0.30, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sample["actions_cartesian"][0].numpy(),
        np.array([0.60, 0.00, 0.30, 0.05, 0.0, 0.0, 11.0], dtype=np.float32),
        atol=1e-6,
    )
    assert sample["actions_cartesian"][-1, 0] > sample["actions_cartesian"][0, 0]


def test_so100_force_mode_loads_force_proxy(tmp_path: Path) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(mode="camera_frame_ypr_force"),
        transform_list=So100SingleArm.get_transform_list(
            mode="camera_frame_ypr_force",
            chunk_length=64,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    sample = dataset[0]

    assert tuple(sample["observations.state.ee_pose"].shape) == (7,)
    assert tuple(sample["observations.state.force_proxy"].shape) == (12,)
    assert tuple(sample["actions_cartesian"].shape) == (64, 7)
    assert torch.isfinite(sample["observations.state.force_proxy"]).all()
    np.testing.assert_allclose(
        sample["observations.state.force_proxy"].numpy(),
        np.arange(12, dtype=np.float32),
        atol=1e-6,
    )


def test_so100_joint_history_is_left_padded_and_causally_aligned(
    tmp_path: Path,
) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(
            mode="joint_load_dual_camera",
            history_horizon=4,
            include_action_history=True,
        ),
        transform_list=So100SingleArm.get_transform_list(
            mode="joint_load_dual_camera",
            chunk_length=8,
            include_action_history=True,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    first = dataset[0]
    assert tuple(first["observations.images.front_img_1"].shape) == (
        4,
        3,
        12,
        16,
    )
    assert tuple(first["observations.images.front_img_2"].shape) == (
        4,
        3,
        12,
        16,
    )
    assert tuple(first["observations.state.joint_pos"].shape) == (4, 6)
    assert tuple(first["observations.state.joint_load"].shape) == (4, 6)
    assert tuple(first["observations.history.actions_joint"].shape) == (4, 6)
    assert first["history_pad_mask"].tolist() == [False, False, False, True]
    assert first["history_action_pad_mask"].tolist() == [
        False,
        False,
        False,
        False,
    ]
    assert torch.count_nonzero(
        first["observations.history.actions_joint"]
    ).item() == 0
    assert torch.equal(
        first["observations.state.joint_pos"][0],
        first["observations.state.joint_pos"][-1],
    )

    fourth = dataset[3]
    assert fourth["history_pad_mask"].tolist() == [True, True, True, True]
    assert fourth["history_action_pad_mask"].tolist() == [
        False,
        True,
        True,
        True,
    ]
    expected_previous_commands = (
        np.arange(3 * 6, dtype=np.float32).reshape(3, 6) / 10.0 + 10.0
    )
    np.testing.assert_allclose(
        fourth["observations.history.actions_joint"][1:].numpy(),
        expected_previous_commands,
        atol=1e-6,
    )


def test_so100_camera_only_history_keeps_proprio_current_only(
    tmp_path: Path,
) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(
            mode="joint_load_dual_camera",
            history_horizon=4,
            history_modalities=["camera"],
            include_action_history=False,
        ),
        transform_list=So100SingleArm.get_transform_list(
            mode="joint_load_dual_camera",
            chunk_length=8,
            include_action_history=False,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    sample = dataset[3]
    assert tuple(sample["observations.images.front_img_1"].shape) == (
        4,
        3,
        12,
        16,
    )
    assert tuple(sample["observations.images.front_img_2"].shape) == (
        4,
        3,
        12,
        16,
    )
    assert tuple(sample["observations.state.joint_pos"].shape) == (6,)
    assert tuple(sample["observations.state.joint_load"].shape) == (6,)
    assert "observations.history.actions_joint" not in sample
    assert "history_action_pad_mask" not in sample
    assert sample["history_pad_mask"].tolist() == [True, True, True, True]




def test_so100_query_relative_joint_actions_use_one_anchor_and_absolute_gripper(
    tmp_path: Path,
) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(
            mode="joint_load_dual_camera",
            history_horizon=4,
            history_modalities=["camera"],
            include_action_history=False,
        ),
        transform_list=So100SingleArm.get_transform_list(
            mode="joint_load_dual_camera",
            chunk_length=8,
            include_action_history=False,
            relative_joint_actions=True,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    sample = dataset[2]
    assert "actions_joint" not in sample
    relative = sample["actions_joint_query_delta"]
    assert tuple(relative.shape) == (8, 6)

    query_joint = np.arange(12, 18, dtype=np.float32) / 10.0
    first_absolute_command = query_joint + 10.0
    last_absolute_command = np.arange(24, 30, dtype=np.float32) / 10.0 + 10.0
    np.testing.assert_allclose(
        relative[0, :5].numpy(),
        first_absolute_command[:5] - query_joint[:5],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        relative[-1, :5].numpy(),
        last_absolute_command[:5] - query_joint[:5],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        relative[[0, -1], 5].numpy(),
        np.array([first_absolute_command[5], last_absolute_command[5]]),
        atol=1e-6,
    )

def test_so100_strided_history_is_latest_anchored(tmp_path: Path) -> None:
    _write_so100_zarr(tmp_path)
    resolver = LocalEpisodeResolver(
        folder_path=tmp_path,
        key_map=So100SingleArm.get_keymap(
            mode="joint_load_dual_camera",
            history_horizon=3,
            history_stride=2,
            history_modalities=["camera"],
            include_action_history=False,
        ),
        transform_list=So100SingleArm.get_transform_list(
            mode="joint_load_dual_camera",
            chunk_length=8,
            include_action_history=False,
        ),
    )
    dataset = MultiDataset._from_resolver(
        resolver=resolver,
        filters=DatasetFilter(),
        mode="total",
        valid_ratio=0.0,
    )

    # At t=4, latest-anchored stride 2 selects frames [0, 2, 4].
    last = dataset[4]
    assert last["history_pad_mask"].tolist() == [True, True, True]
    front = last["observations.images.front_img_1"]
    assert tuple(front.shape) == (3, 3, 12, 16)
    np.testing.assert_allclose(
        front[:, 2].mean(dim=(1, 2)).numpy(),
        np.array([0.0, 40.0, 80.0], dtype=np.float32) / 255.0,
        atol=2.0 / 255.0,
    )

    # At t=1, the only valid latest-anchored sample is frame 1; the two
    # unavailable earlier samples are repeat-first padding and stay masked.
    early = dataset[1]
    assert early["history_pad_mask"].tolist() == [False, False, True]
    assert torch.equal(
        early["observations.images.front_img_1"][0],
        early["observations.images.front_img_1"][-1],
    )
