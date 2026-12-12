from __future__ import annotations

import json

import numpy as np

from egomimic.robot.pingti_hpt_target_conditioned_receding_rollout import (
    OptionalTargetProvider,
)


def _write(path, **overrides) -> None:
    payload = {
        "capture_timestamp_s": 100.0,
        "valid": True,
        "bbox": [0.5, 0.4, 0.2, 0.25],
        "velocity": [0.1, -0.2, 0.0, 0.0],
        "track_id": "apricot-7",
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_provider_commits_one_identity_and_rejects_switch(tmp_path) -> None:
    snapshot = tmp_path / "target.json"
    _write(snapshot)
    provider = OptionalTargetProvider(snapshot, max_age_s=0.2, release_after_s=0.5)
    condition, debug = provider.condition(now_s=100.05)
    assert debug["valid"]
    assert condition.shape == (10,)
    assert condition[0] == 1

    _write(snapshot, track_id="apricot-8", capture_timestamp_s=100.1)
    condition, debug = provider.condition(now_s=100.15)
    assert not debug["valid"]
    np.testing.assert_array_equal(condition, np.zeros(10, dtype=np.float32))
    assert provider.committed_track_id == "apricot-7"


def test_provider_fails_closed_when_snapshot_is_stale(tmp_path) -> None:
    snapshot = tmp_path / "target.json"
    _write(snapshot)
    provider = OptionalTargetProvider(snapshot, max_age_s=0.2, release_after_s=0.5)
    condition, debug = provider.condition(now_s=100.3)
    assert debug["reason"] == "stale"
    np.testing.assert_array_equal(condition, np.zeros(10, dtype=np.float32))


def test_provider_releases_stale_identity_and_accepts_next_target(tmp_path) -> None:
    snapshot = tmp_path / "target.json"
    _write(snapshot)
    provider = OptionalTargetProvider(snapshot, max_age_s=0.2, release_after_s=0.5)
    provider.condition(now_s=100.05)
    condition, debug = provider.condition(now_s=100.60)
    assert not debug["valid"]
    assert provider.committed_track_id is None

    _write(snapshot, track_id="apricot-8", capture_timestamp_s=100.65)
    # Force a refresh even on filesystems whose mtime has coarse resolution.
    provider.last_mtime_ns = None
    condition, debug = provider.condition(now_s=100.70)
    assert debug["valid"]
    assert provider.committed_track_id == "apricot-8"
    assert condition[0] == 1


def test_provider_supports_explicit_target_off() -> None:
    provider = OptionalTargetProvider(None)
    condition, debug = provider.condition(now_s=100.0)
    assert debug["reason"] == "no_snapshot"
    np.testing.assert_array_equal(condition, np.zeros(10, dtype=np.float32))


def test_provider_accepts_canonical_live_tracker_contract(tmp_path) -> None:
    snapshot = tmp_path / "target.json"
    snapshot.write_text(
        json.dumps(
            {
                "camera_timestamp_ns": 100_000_000_000,
                "target_valid": True,
                "target_instance_id": 12,
                "bbox_cxcywh": [0.62, 0.38, 0.14, 0.19],
                "velocity_cxcywh_per_s": [0.2, -0.1, 0.01, -0.02],
                "source": "sam2_flow",
                "tracker_state": "COMMITTED",
            }
        ),
        encoding="utf-8",
    )
    provider = OptionalTargetProvider(snapshot, max_age_s=0.2, release_after_s=0.5)
    condition, debug = provider.condition(now_s=100.05)

    np.testing.assert_allclose(
        condition,
        [1.0, 0.62, 0.38, 0.14, 0.19, 0.05, 0.2, -0.1, 0.01, -0.02],
        atol=1e-5,
    )
    assert debug["committed_track_id"] == "12"
    assert debug["source"] == "sam2_flow"
    assert debug["tracker_state"] == "COMMITTED"
