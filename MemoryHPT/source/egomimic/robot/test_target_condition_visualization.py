from __future__ import annotations

import json

import numpy as np

from egomimic.robot.target_condition_visualization import (
    draw_target_tracker_overlay,
    read_atomic_json,
)


def test_overlay_draws_candidates_target_and_sam2_mask_without_mutating_input() -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    original = image.copy()
    payload = {
        "camera_timestamp_ns": 10_000_000_000,
        "target_valid": True,
        "target_instance_id": "apricot-2",
        "bbox_cxcywh": [0.55, 0.45, 0.25, 0.3],
        "source": "sam2_flow",
        "tracker_state": "COMMITTED",
        "detector_candidates": [
            {
                "candidate_id": "det-0",
                "bbox_cxcywh": [0.2, 0.3, 0.15, 0.2],
                "score": 0.87,
            },
            {
                "candidate_id": "det-1",
                "bbox_cxcywh": [0.55, 0.45, 0.25, 0.3],
                "score": 0.91,
                "selected": True,
            },
        ],
        "sam2_mask_contours": [
            [[0.48, 0.35], [0.62, 0.35], [0.62, 0.55], [0.48, 0.55]]
        ],
        "latency_ms": {"detector": 7.1, "sam2": 30.2, "flow": 1.4},
    }

    rendered = draw_target_tracker_overlay(image, payload, now_s=10.04)

    np.testing.assert_array_equal(image, original)
    assert rendered.shape == image.shape
    assert rendered.dtype == np.uint8
    assert np.count_nonzero(rendered) > 0


def test_atomic_json_reader_reuses_cached_payload(tmp_path) -> None:
    path = tmp_path / "target.json"
    path.write_text(json.dumps({"target_valid": False}), encoding="utf-8")
    payload, mtime_ns = read_atomic_json(path)
    cached, cached_mtime_ns = read_atomic_json(
        path,
        previous_mtime_ns=mtime_ns,
        previous_payload=payload,
    )

    assert cached is payload
    assert cached_mtime_ns == mtime_ns
