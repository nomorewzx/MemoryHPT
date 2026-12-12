import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import lightning
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from egomimic.inference import MemoryHPTPolicy, ObservationHistory, rgb_image
from egomimic.pl_utils.pl_model import ModelWrapper
from egomimic.rldb.embodiment.embodiment import get_embodiment_id
from egomimic.rldb.zarr.utils import DataSchematic


def _wrapper(domain, action_dim, camera_count, temporal=True):
    """A real, randomly initialized HPT/FM checkpoint with small CPU inputs."""
    root = Path(__file__).resolve().parents[1]
    config = OmegaConf.to_container(
        OmegaConf.load(
            root
            / "hydra_configs/model/hpt_bc_so100_singlearm_joint_load_dual_camera_history8_camera_only_relative_joint_tiny.yaml"
        )
    )
    model = config["robomimic_model"]
    source_domain = "so100_singlearm"
    for field in ("stem_specs", "head_specs"):
        model[field] = {domain: model[field][source_domain]}
    model["domains"] = [domain]
    model["device"] = "cpu"
    model["ac_keys"] = {domain: "command"}
    model["stem_specs"][domain]["state_joint_pos"]["input_dim"] = 3
    model["stem_specs"][domain]["state_joint_load"]["input_dim"] = 2
    cameras = [f"view_{i}" for i in range(camera_count)]
    model["shared_obs_keys"] = cameras
    for field in ("shared_stem_specs", "encoder_specs"):
        template = model[field]["front_img_1"]
        model[field] = {camera: deepcopy(template) for camera in cameras}
    trunk = model["trunk"]
    trunk["num_blocks"] = 1
    trunk["action_horizon"] = 4
    trunk["observation_horizon"] = 3 if temporal else 1
    trunk["temporal_memory"].update(
        enabled=temporal,
        history_horizon=3,
        history_stride=2,
        num_layers=1,
        temporal_modalities=cameras,
    )
    head = model["head_specs"][domain]
    head.update(
        action_horizon=4, num_inference_steps=2, infer_ac_dims={domain: action_dim}
    )
    head["model"].update(act_dim=action_dim, act_seq=4, nblocks=1)
    schema = {
        camera: {"key_type": "camera_keys", "zarr_key": f"rgb.{camera}"}
        for camera in cameras
    }
    schema.update(
        {
            "joint_pos": {"key_type": "proprio_keys", "zarr_key": "sensors.position"},
            "joint_load": {"key_type": "proprio_keys", "zarr_key": "sensors.load"},
            "command": {"key_type": "action_keys", "zarr_key": "actuator.command"},
        }
    )
    sample = {
        f"rgb.{camera}": torch.rand((3, 3, 32, 32) if temporal else (3, 32, 32))
        for camera in cameras
    }
    sample.update(
        {
            "sensors.position": torch.tensor([1.0, 2.0, 3.0]),
            "sensors.load": torch.tensor([0.5, 0.7]),
            "actuator.command": torch.zeros(4, action_dim),
        }
    )
    if temporal:
        schema["history_pad_mask"] = {
            "key_type": "metadata_keys",
            "zarr_key": "history_pad_mask",
        }
        sample["history_pad_mask"] = torch.tensor([False, True, True])
    schematic = DataSchematic({domain: schema}, norm_mode="zscore")
    schematic.infer_shapes_from_batch(sample)
    embodiment_id = get_embodiment_id(domain)
    schematic.norm_stats[embodiment_id] = {
        key: {"mean": torch.full((dim,), 2.0), "std": torch.full((dim,), 3.0)}
        for key, dim in (("joint_pos", 3), ("joint_load", 2), ("command", action_dim))
    }
    wrapper = ModelWrapper(
        config_tree=OmegaConf.create({"model": config}),
        data_schematic_state=schematic.to_state(),
    )
    sample.pop("actuator.command")
    return wrapper, sample


@pytest.mark.parametrize(
    "domain,action_dim,cameras,temporal",
    [
        ("so100_singlearm", 6, 2, True),
        ("eva_bimanual", 14, 3, True),
        ("eva_right_arm", 7, 1, False),
    ],
)
def test_real_hpt_checkpoint_roundtrip_matches_direct_inference(
    tmp_path, domain, action_dim, cameras, temporal
):
    wrapper, sample = _wrapper(domain, action_dim, cameras, temporal)
    path = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": wrapper.state_dict(),
            "hyper_parameters": dict(wrapper.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        path,
    )
    policy = MemoryHPTPolicy.from_checkpoint(path, embodiment=domain)
    assert policy.action_shape == (4, action_dim)
    assert len(policy.camera_keys) == cameras
    assert policy.temporal_keys == (policy.camera_keys if temporal else set())
    before = {key: value.clone() for key, value in sample.items()}
    torch.manual_seed(17)
    actual = policy.predict(sample)
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    batch["actuator.command"] = torch.zeros(1, 4, action_dim)
    with torch.inference_mode():
        processed = policy.model.process_batch_for_training({domain: batch})
        # Confirm the persisted normalization is used, rather than identity scaling.
        torch.testing.assert_close(
            processed[policy.embodiment_id]["joint_pos"],
            (sample["sensors.position"][None] - 2.0) / (3.0 + 1e-6),
        )
        torch.manual_seed(17)
        expected = policy.model.forward_eval(processed)[f"{domain}_command"][0].numpy()
    np.testing.assert_allclose(actual, expected)
    for key in sample:
        torch.testing.assert_close(sample[key], before[key])
    assert actual.shape == (4, action_dim)
    assert np.isfinite(actual).all()


@pytest.fixture
def policy_sample():
    wrapper, sample = _wrapper("eva_bimanual", 14, 3)
    return MemoryHPTPolicy(wrapper, embodiment="eva_bimanual"), sample


@pytest.mark.parametrize(
    "failure",
    ["missing", "extra", "shape", "nan", "uint8", "range", "mask_dtype", "mask_latest"],
)
def test_rejects_invalid_observations_before_forward(
    policy_sample, monkeypatch, failure
):
    policy, sample = policy_sample

    def no_forward(*args, **kwargs):
        pytest.fail("Invalid input reached the model")

    monkeypatch.setattr(policy.model, "forward_eval", no_forward)
    if failure == "missing":
        sample.pop("sensors.position")
    elif failure == "extra":
        sample["wrong.camera"] = torch.zeros(3, 32, 32)
    elif failure == "shape":
        sample["sensors.position"] = torch.zeros(6)
    elif failure == "nan":
        sample["sensors.position"][0] = float("nan")
    elif failure == "uint8":
        sample["rgb.view_0"] = sample["rgb.view_0"].to(torch.uint8)
    elif failure == "range":
        sample["rgb.view_0"][0, 0, 0, 0] = 255.0
    elif failure == "mask_dtype":
        sample["history_pad_mask"] = sample["history_pad_mask"].float()
    elif failure == "mask_latest":
        sample["history_pad_mask"][-1] = False
    with pytest.raises(ValueError):
        policy.predict(sample)


def test_rejects_nonfinite_model_output(policy_sample, monkeypatch):
    policy, sample = policy_sample
    monkeypatch.setattr(
        policy.model,
        "forward_eval",
        lambda batch: {policy.prediction_key: torch.full((1, 4, 14), float("nan"))},
    )
    with pytest.raises(ValueError, match="non-finite"):
        policy.predict(sample)


def test_missing_domain_fails_clearly(policy_sample):
    policy, _ = policy_sample
    with pytest.raises(ValueError, match="no action head"):
        MemoryHPTPolicy(policy.wrapper, embodiment="so100_singlearm")


def test_history_is_causal_strided_and_resettable():
    history = ObservationHistory(3, ["camera"], stride=2)
    with pytest.raises(RuntimeError):
        history.sample()
    for step in range(6):
        observation = {"camera": np.array([step]), "state": np.array([step * 10])}
        history.append(observation)
        observation["camera"][:] = -999  # simulate a camera SDK reusing memory
        sample = history.sample()
        if step == 1:
            assert sample["camera"].ravel().tolist() == [1, 1, 1]
            assert sample["history_pad_mask"].tolist() == [False, False, True]
    assert sample["camera"].ravel().tolist() == [1, 3, 5]
    assert sample["state"].tolist() == [50]
    sample["camera"][:] = -1
    assert history.sample()["camera"].ravel().tolist() == [1, 3, 5]
    history.reset()
    history.append({"camera": np.array([7]), "state": np.array([70])})
    assert history.sample()["history_pad_mask"].tolist() == [False, False, True]


def test_rgb_conversion_preserves_channels_and_scale():
    image = np.zeros((2, 4, 3), dtype=np.uint8)
    image[..., 0] = 255
    chw = rgb_image(image)
    assert chw.shape == (3, 2, 4)
    assert chw.dtype == np.float32
    assert np.all(chw[0] == 1) and np.all(chw[1:] == 0)
    with pytest.raises(ValueError):
        rgb_image(image.astype(np.float32))


def test_npz_cli_runs_without_a_robot(tmp_path, monkeypatch):
    from egomimic.inference.__main__ import main

    wrapper, sample = _wrapper("eva_right_arm", 7, 1, temporal=False)
    checkpoint = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": wrapper.state_dict(),
            "hyper_parameters": dict(wrapper.hparams),
            "pytorch-lightning_version": lightning.__version__,
        },
        checkpoint,
    )
    observation = tmp_path / "observation.npz"
    np.savez(observation, **{key: value.numpy() for key, value in sample.items()})
    output = tmp_path / "output/actions.npy"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference",
            "--checkpoint",
            str(checkpoint),
            "--embodiment",
            "eva_right_arm",
            "--describe",
            "--input-npz",
            str(observation),
            "--output-npy",
            str(output),
        ],
    )
    main()
    assert np.load(output).shape == (4, 7)


@pytest.mark.parametrize("dry_run", [True, False])
def test_robot_example_observes_every_tick_and_anchors_at_query(monkeypatch, dry_run):
    from examples import custom_robot_inference as example

    monkeypatch.setattr(example.time, "sleep", lambda seconds: None)
    samples, sent, queries = [], [], []
    shared_sensor_buffer = np.zeros(1)

    def predict(sample):
        samples.append(sample)
        shared_sensor_buffer[:] = -999  # SDK updates during model execution
        return np.ones((4, 7), dtype=np.float32)

    policy = SimpleNamespace(
        action_shape=(4, 7),
        history_horizon=3,
        history_stride=1,
        temporal_keys={"rgb"},
        mask_keys={"history_pad_mask"},
        model=SimpleNamespace(history_action_keys={}),
        embodiment_id=6,
        predict=predict,
    )

    class Robot:
        ticks = 0
        connected = False
        closed = False

        def connect(self):
            self.connected = True

        def observe(self):
            assert self.connected
            shared_sensor_buffer[:] = self.ticks
            frame = {"rgb": np.array([self.ticks]), "state": shared_sensor_buffer}
            self.ticks += 1
            return frame

        def decode_actions(self, actions, query_observation):
            anchor = query_observation["state"][0]
            queries.append(anchor)
            return actions + anchor

        def send_action(self, command):
            sent.append(command)

        def close(self):
            self.closed = True

    robot = Robot()
    example.run(
        policy, robot, control_hz=30, execute_steps=2, max_steps=5, dry_run=dry_run
    )
    assert robot.ticks == 5 and robot.closed
    assert queries == [0, 2, 4]
    assert samples[0]["history_pad_mask"].tolist() == [False, False, True]
    assert samples[1]["rgb"].ravel().tolist() == [0, 1, 2]
    assert samples[2]["rgb"].ravel().tolist() == [2, 3, 4]
    assert [command[0] for command in sent] == ([] if dry_run else [1, 1, 3, 3, 5])


def test_robot_example_closes_after_prediction_failure(monkeypatch):
    from examples import custom_robot_inference as example

    def fail(sample):
        raise ValueError("incompatible observation")

    closed, sent = [], []
    policy = SimpleNamespace(
        action_shape=(4, 7),
        history_horizon=1,
        history_stride=1,
        temporal_keys=set(),
        mask_keys=set(),
        model=SimpleNamespace(),
        embodiment_id=6,
        predict=fail,
    )
    robot = SimpleNamespace(
        connect=lambda: None,
        observe=lambda: {"state": np.zeros(3)},
        send_action=lambda command: sent.append(command),
        close=lambda: closed.append(True),
    )
    with pytest.raises(ValueError, match="incompatible"):
        example.run(
            policy, robot, control_hz=30, execute_steps=2, max_steps=5, dry_run=False
        )
    assert closed == [True] and not sent
