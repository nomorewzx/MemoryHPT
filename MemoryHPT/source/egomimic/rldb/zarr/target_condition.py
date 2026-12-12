"""Target-condition data adapters for SO100/PingTi HPT training.

The stored condition is always the ten-dimensional vector

    [valid, cx, cy, w, h, age_s, vx, vy, vw, vh]

where boxes and velocities use normalized wrist-camera coordinates.  A zero
vector is the canonical no-target representation.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np

from egomimic.rldb.embodiment.so100 import So100SingleArm
from egomimic.rldb.zarr.zarr_dataset_multi import MultiDataset, ZarrDataset


logger = logging.getLogger(__name__)

TARGET_CONDITION_KEY = "target_condition"
TARGET_CONDITION_B_KEY = "target_condition_b"
TARGET_PAIR_VALID_KEY = "target_pair_valid"
TARGET_CONDITION_DIM = 10


class TargetConditionedSo100SingleArm:
    """Build the normal SO100 key map plus a current-frame target condition."""

    @classmethod
    def get_keymap(cls, **kwargs) -> dict[str, dict[str, Any]]:
        keymap = So100SingleArm.get_keymap(**kwargs)
        keymap[TARGET_CONDITION_KEY] = {
            "key_type": "proprio_keys",
            "zarr_key": TARGET_CONDITION_KEY,
        }
        return keymap


class CounterfactualTargetConditionedSo100SingleArm(TargetConditionedSo100SingleArm):
    """Add sparse real-A/real-B training metadata to the normal target key map."""

    @classmethod
    def get_keymap(cls, **kwargs) -> dict[str, dict[str, Any]]:
        keymap = super().get_keymap(**kwargs)
        keymap[TARGET_CONDITION_B_KEY] = {
            "key_type": "metadata_keys",
            "zarr_key": TARGET_CONDITION_B_KEY,
        }
        keymap[TARGET_PAIR_VALID_KEY] = {
            "key_type": "metadata_keys",
            "zarr_key": TARGET_PAIR_VALID_KEY,
        }
        return keymap


class TargetConditionOversampler:
    """Create a deterministic epoch with controlled target-valid frequency."""

    def __init__(
        self,
        target_fraction: float = 0.5,
        epoch_size: int | None = None,
        target_zarr_key: str = TARGET_CONDITION_KEY,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= float(target_fraction) <= 1.0:
            raise ValueError("target_fraction must be in [0, 1]")
        if epoch_size is not None and int(epoch_size) <= 0:
            raise ValueError("epoch_size must be positive")
        self.target_fraction = float(target_fraction)
        self.epoch_size = None if epoch_size is None else int(epoch_size)
        self.target_zarr_key = str(target_zarr_key)
        self.seed = int(seed)
        self.last_summary: dict[str, Any] = {}

    def build_index_map(
        self,
        datasets: dict[str, "MultiDataset | ZarrDataset"],
        base_index_map: list[tuple[str, int]],
    ) -> list[tuple[str, int]]:
        valid: list[tuple[str, int]] = []
        invalid: list[tuple[str, int]] = []
        for dataset_name, dataset in datasets.items():
            if isinstance(dataset, MultiDataset):
                raise ValueError(
                    "TargetConditionOversampler does not support nested MultiDataset"
                )
            store = dataset.episode_reader._store
            if self.target_zarr_key not in store:
                raise KeyError(
                    f"{dataset.episode_path} has no {self.target_zarr_key!r} array"
                )
            condition = np.asarray(store[self.target_zarr_key][:])
            if condition.shape != (len(dataset), TARGET_CONDITION_DIM):
                raise ValueError(
                    f"Expected {(len(dataset), TARGET_CONDITION_DIM)} target condition "
                    f"for {dataset.episode_path}, got {condition.shape}"
                )
            for frame_index in range(len(dataset)):
                item = (dataset_name, frame_index)
                if float(condition[frame_index, 0]) >= 0.5:
                    valid.append(item)
                else:
                    invalid.append(item)

        epoch_size = self.epoch_size or len(base_index_map)
        valid_count = int(round(epoch_size * self.target_fraction))
        invalid_count = epoch_size - valid_count
        if valid_count and not valid:
            raise ValueError("No target-valid frames are available")
        if invalid_count and not invalid:
            raise ValueError("No no-target frames are available")

        rng = random.Random(self.seed)

        def sample(pool: list[tuple[str, int]], count: int):
            if count <= len(pool):
                return rng.sample(pool, count)
            return [rng.choice(pool) for _ in range(count)]

        output = sample(valid, valid_count) + sample(invalid, invalid_count)
        rng.shuffle(output)
        self.last_summary = {
            "base_len": len(base_index_map),
            "epoch_size": epoch_size,
            "available_target": len(valid),
            "available_no_target": len(invalid),
            "sampled_target": valid_count,
            "sampled_no_target": invalid_count,
            "target_fraction": self.target_fraction,
        }
        logger.info("TargetConditionOversampler summary: %s", self.last_summary)
        return output


class TargetConditionHardPairSampler(TargetConditionOversampler):
    """Balance target on/off frames and reserve a quota for real A/B pairs.

    Pair rows are a subset of target-valid rows. They are sampled separately,
    while ordinary target-valid rows exclude pairs so the requested fractions
    are exact.
    """

    def __init__(
        self,
        target_fraction: float = 0.5,
        hard_pair_fraction: float = 0.125,
        epoch_size: int | None = None,
        target_zarr_key: str = TARGET_CONDITION_KEY,
        pair_valid_zarr_key: str = TARGET_PAIR_VALID_KEY,
        seed: int = 42,
    ) -> None:
        super().__init__(
            target_fraction=target_fraction,
            epoch_size=epoch_size,
            target_zarr_key=target_zarr_key,
            seed=seed,
        )
        if not 0.0 <= float(hard_pair_fraction) <= self.target_fraction:
            raise ValueError(
                "hard_pair_fraction must be in [0, target_fraction]"
            )
        self.hard_pair_fraction = float(hard_pair_fraction)
        self.pair_valid_zarr_key = str(pair_valid_zarr_key)

    def build_index_map(
        self,
        datasets: dict[str, "MultiDataset | ZarrDataset"],
        base_index_map: list[tuple[str, int]],
    ) -> list[tuple[str, int]]:
        pairs: list[tuple[str, int]] = []
        ordinary_valid: list[tuple[str, int]] = []
        invalid: list[tuple[str, int]] = []
        for dataset_name, dataset in datasets.items():
            if isinstance(dataset, MultiDataset):
                raise ValueError(
                    "TargetConditionHardPairSampler does not support nested MultiDataset"
                )
            store = dataset.episode_reader._store
            for key in (self.target_zarr_key, self.pair_valid_zarr_key):
                if key not in store:
                    raise KeyError(f"{dataset.episode_path} has no {key!r} array")
            condition = np.asarray(store[self.target_zarr_key][:])
            pair_valid = np.asarray(store[self.pair_valid_zarr_key][:]).reshape(-1)
            if condition.shape != (len(dataset), TARGET_CONDITION_DIM):
                raise ValueError(
                    f"Expected {(len(dataset), TARGET_CONDITION_DIM)} target condition "
                    f"for {dataset.episode_path}, got {condition.shape}"
                )
            if pair_valid.shape != (len(dataset),):
                raise ValueError(
                    f"Expected {(len(dataset),)} pair mask for {dataset.episode_path}, "
                    f"got {pair_valid.shape}"
                )
            for frame_index in range(len(dataset)):
                item = (dataset_name, frame_index)
                target_is_valid = float(condition[frame_index, 0]) >= 0.5
                pair_is_valid = float(pair_valid[frame_index]) >= 0.5
                if pair_is_valid and not target_is_valid:
                    raise ValueError(
                        f"Pair row is target-invalid: {dataset.episode_path}:{frame_index}"
                    )
                if pair_is_valid:
                    pairs.append(item)
                elif target_is_valid:
                    ordinary_valid.append(item)
                else:
                    invalid.append(item)

        epoch_size = self.epoch_size or len(base_index_map)
        pair_count = int(round(epoch_size * self.hard_pair_fraction))
        target_count = int(round(epoch_size * self.target_fraction))
        ordinary_valid_count = target_count - pair_count
        invalid_count = epoch_size - target_count
        requested = (
            (pairs, pair_count, "hard-pair"),
            (ordinary_valid, ordinary_valid_count, "ordinary target-valid"),
            (invalid, invalid_count, "target-off"),
        )
        for pool, count, label in requested:
            if count and not pool:
                raise ValueError(f"No {label} frames are available")

        rng = random.Random(self.seed)

        def sample(pool: list[tuple[str, int]], count: int):
            if count <= len(pool):
                return rng.sample(pool, count)
            return [rng.choice(pool) for _ in range(count)]

        output: list[tuple[str, int]] = []
        for pool, count, _ in requested:
            output.extend(sample(pool, count))
        rng.shuffle(output)
        self.last_summary = {
            "base_len": len(base_index_map),
            "epoch_size": epoch_size,
            "available_hard_pair": len(pairs),
            "available_ordinary_target": len(ordinary_valid),
            "available_no_target": len(invalid),
            "sampled_hard_pair": pair_count,
            "sampled_ordinary_target": ordinary_valid_count,
            "sampled_no_target": invalid_count,
            "target_fraction": self.target_fraction,
            "hard_pair_fraction": self.hard_pair_fraction,
        }
        logger.info("TargetConditionHardPairSampler summary: %s", self.last_summary)
        return output
