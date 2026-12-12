from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from egomimic.algo.hpt import HPTModel
from egomimic.models.target_condition import OptionalTargetConditionStem
from egomimic.rldb.zarr.target_condition import (
    TargetConditionHardPairSampler,
    TargetConditionOversampler,
)
from egomimic.rldb.zarr.utils import DataSchematic


def test_target_condition_is_not_normalized() -> None:
    schematic = DataSchematic(
        schematic_dict={
            "so100_singlearm": {
                "target_condition": {
                    "key_type": "proprio_keys",
                    "zarr_key": "target_condition",
                    "normalize": False,
                }
            }
        },
        norm_mode="quantile",
    )
    embodiment = next(iter(schematic.embodiments))
    value = torch.tensor([[0.0, 0.0], [1.0, 0.5]])
    output = schematic.normalize_data({"target_condition": value}, embodiment)
    assert torch.equal(output["target_condition"], value)


def test_optional_stem_uses_null_token_for_invalid() -> None:
    stem = OptionalTargetConditionStem(
        output_dim=16,
        widths=(16,),
        condition_dropout=0.0,
        learned_null=False,
    ).eval()
    x = torch.zeros(2, 1, 1, 10)
    x[1, 0, 0] = torch.tensor(
        [1.0, 0.5, 0.5, 0.2, 0.2, 0.0, 0.1, -0.1, 0.0, 0.0]
    )
    output = stem.compute_latent(x)
    assert output.shape == (2, 1, 16)
    assert torch.count_nonzero(output[0]) == 0
    assert torch.count_nonzero(output[1]) > 0


def test_target_stem_preserves_hpt_specs_contract() -> None:
    specs = SimpleNamespace(random_horizon_masking=False)
    stem = OptionalTargetConditionStem(specs=specs)
    assert stem.specs is specs
    assert stem.add_input_positional_embedding is False


def test_hpt_does_not_add_positional_embedding_to_target_condition() -> None:
    model = HPTModel(
        embed_dim=16,
        num_blocks=1,
        num_heads=4,
        no_trunk=True,
    )
    stem = OptionalTargetConditionStem(
        output_dim=16,
        widths=(16,),
        condition_dropout=0.0,
    ).eval()
    model.stems = torch.nn.ModuleDict({"test_state_target_condition": stem})
    model.modalities = {"test": ["state_target_condition"]}
    model.shared_keys = []

    captured: dict[str, torch.Tensor] = {}

    def capture_mlp_input(_module, args) -> None:
        captured["value"] = args[0].detach().clone()

    hook = stem.net[0].register_forward_pre_hook(capture_mlp_input)
    raw = torch.tensor(
        [[[[1.0, 0.23, 0.61, 0.17, 0.29, 0.4, 0.8, -0.4, 0.2, -0.6]]]]
    )
    try:
        model.stem_process("test", {"state_target_condition": raw.clone()})
    finally:
        hook.remove()

    expected = raw[:, 0, 0].clone()
    expected[:, 5] /= stem.max_age_s
    expected[:, 6:10] /= stem.velocity_scale
    torch.testing.assert_close(captured["value"], expected)


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, _item):
        return self.value


class _Reader:
    def __init__(self, value, pair_valid=None):
        self._store = {"target_condition": _Array(value)}
        if pair_valid is not None:
            self._store["target_pair_valid"] = _Array(pair_valid)


class _Dataset:
    def __init__(self, value, pair_valid=None):
        self.episode_reader = _Reader(value, pair_valid)
        self.episode_path = "episode.zarr"
        self._length = len(value)

    def __len__(self):
        return self._length


def test_target_condition_oversampler_balances_valid_and_invalid() -> None:
    condition = np.zeros((10, 10), dtype=np.float32)
    condition[:2, 0] = 1.0
    dataset = _Dataset(condition)
    base = [("episode", index) for index in range(10)]
    sampler = TargetConditionOversampler(
        target_fraction=0.5, epoch_size=20, seed=7
    )
    output = sampler.build_index_map({"episode": dataset}, base)
    valid_count = sum(index < 2 for _, index in output)
    assert len(output) == 20
    assert valid_count == 10


def test_hard_pair_sampler_reserves_exact_pair_quota() -> None:
    condition = np.zeros((10, 10), dtype=np.float32)
    condition[:4, 0] = 1.0
    pair_valid = np.zeros((10, 1), dtype=np.float32)
    pair_valid[:2, 0] = 1.0
    dataset = _Dataset(condition, pair_valid)
    base = [("episode", index) for index in range(10)]
    sampler = TargetConditionHardPairSampler(
        target_fraction=0.5,
        hard_pair_fraction=0.25,
        epoch_size=40,
        seed=7,
    )
    output = sampler.build_index_map({"episode": dataset}, base)
    pair_count = sum(index < 2 for _, index in output)
    ordinary_target_count = sum(2 <= index < 4 for _, index in output)
    target_off_count = sum(index >= 4 for _, index in output)
    assert len(output) == 40
    assert (pair_count, ordinary_target_count, target_off_count) == (10, 10, 20)
