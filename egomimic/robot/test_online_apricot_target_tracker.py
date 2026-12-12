from __future__ import annotations

from collections import deque

import numpy as np

from egomimic.robot.online_apricot_target_tracker import (
    AsyncOnlineTargetProducer,
    CausalApricotTracker,
    DeferredSamResult,
    Detection,
    FramePacket,
    OnlineTrackerConfig,
)


class SequenceDetector:
    def __init__(self, sequence):
        self.sequence = deque(sequence)
        self.calls = 0

    def detect(self, _image_rgb):
        self.calls += 1
        return self.sequence.popleft() if self.sequence else []


class BoxSam:
    def __init__(self):
        self.box = None
        self.resets = 0

    @staticmethod
    def _mask(image, box):
        mask = np.zeros(image.shape[:2], dtype=bool)
        x1, y1, x2, y2 = np.round(box).astype(int)
        mask[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = True
        return mask

    def seed(self, image_rgb, bbox_xyxy):
        self.box = np.asarray(bbox_xyxy, dtype=np.float32)
        return self._mask(image_rgb, self.box)

    def track(self, image_rgb):
        return None if self.box is None else self._mask(image_rgb, self.box)

    def reset(self):
        self.box = None
        self.resets += 1


class OffsetBoxSam(BoxSam):
    def seed(self, image_rgb, bbox_xyxy):
        box = np.asarray(bbox_xyxy, dtype=np.float32) + np.asarray(
            [50, 0, 50, 0], dtype=np.float32
        )
        self.box = box
        return self._mask(image_rgb, box)


class FixedFlow:
    def __init__(self, output):
        self.output = np.asarray(output, dtype=np.float32)
        self.seeded = None

    def seed(self, _image_rgb, box):
        self.seeded = np.asarray(box, dtype=np.float32).copy()

    def update(self, _image_rgb):
        return self.output.copy()

    def reset(self):
        self.seeded = None


class DeferredBoxSam(BoxSam):
    deferred = True

    def __init__(self):
        super().__init__()
        self.context_step = -1
        self.context_timestamp_ns = 0
        self.last_submit_accepted = False
        self.pending = None

    def set_frame_context(self, step, timestamp_ns):
        self.context_step = int(step)
        self.context_timestamp_ns = int(timestamp_ns)

    def seed(self, image_rgb, bbox_xyxy):
        self.box = np.asarray(bbox_xyxy, dtype=np.float32)
        self.pending = DeferredSamResult(
            generation=0,
            step=self.context_step,
            timestamp_ns=self.context_timestamp_ns,
            mask=self._mask(image_rgb, self.box),
            latency_ms=10.0,
        )
        self.last_submit_accepted = True
        return None

    def track(self, _image_rgb):
        self.last_submit_accepted = True
        return None

    def poll(self):
        result, self.pending = self.pending, None
        return result


def _config(tmp_path, **overrides):
    values = {
        "snapshot_path": tmp_path / "target.json",
        "yolo_model": tmp_path / "yolo.pt",
        "sam2_checkpoint": tmp_path / "sam.pt",
        "device": "cpu",
        "detector_interval_frames": 1,
        "sam_interval_frames": 2,
        "acquisition_hits": 3,
    }
    values.update(overrides)
    return OnlineTrackerConfig(**values)


def _packet(step, heavy=True):
    # Texture ensures the optical-flow path is also usable after commitment.
    rng = np.random.default_rng(4)
    image = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    return FramePacket(step, 1_000_000_000 + step * 33_333_333, image, heavy)


def _det(box, score=0.7):
    return Detection(np.asarray(box, dtype=np.float32), score, "apricot")


def test_stable_candidate_commits_same_instance(tmp_path):
    detector = SequenceDetector(
        [
            [_det([68, 52, 88, 76])],
            [_det([67, 53, 89, 78])],
            [_det([66, 54, 90, 81])],
        ]
    )
    tracker = CausalApricotTracker(_config(tmp_path), detector, BoxSam())

    assert not tracker.process(_packet(0))["target_valid"]
    assert not tracker.process(_packet(1))["target_valid"]
    committed = tracker.process(_packet(2))

    assert committed["target_valid"]
    assert committed["target_instance_id"] == 1
    assert committed["tracker_state"] == "COMMITTED"
    assert committed["source"] == "sam2"
    assert committed["detector_candidates"][0]["selected"]


def test_ambiguous_adjacent_candidates_do_not_commit(tmp_path):
    close_pair = [
        _det([63, 53, 81, 75], 0.8),
        _det([79, 53, 97, 75], 0.8),
    ]
    detector = SequenceDetector([close_pair, close_pair, close_pair, close_pair])
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_margin=0.20), detector, BoxSam()
    )

    outputs = [tracker.process(_packet(step)) for step in range(4)]

    assert all(not output["target_valid"] for output in outputs)
    assert tracker.state == "ACQUIRE_PENDING"


def test_tracklet_identity_survives_detector_rank_change(tmp_path):
    detector = SequenceDetector(
        [
            [_det([30, 40, 50, 65], 0.85), _det([95, 40, 115, 65], 0.70)],
            [_det([96, 40, 116, 65], 0.88), _det([31, 40, 51, 65], 0.82)],
        ]
    )
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=5), detector, BoxSam()
    )

    first = tracker.process(_packet(0))
    second = tracker.process(_packet(1))

    first_left_to_right = sorted(
        first["detector_candidates"], key=lambda item: item["bbox_cxcywh"][0]
    )
    second_left_to_right = sorted(
        second["detector_candidates"], key=lambda item: item["bbox_cxcywh"][0]
    )
    assert [item["candidate_id"] for item in first_left_to_right] == [
        item["candidate_id"] for item in second_left_to_right
    ]


def test_confidence_can_outweigh_fixed_gripper_geometry(tmp_path):
    near_gripper = _det([70, 75, 90, 100], 0.36)
    far_but_confident = _det([20, 20, 45, 48], 0.90)
    detector = SequenceDetector([[near_gripper, far_but_confident]])
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1, acquisition_margin=0.0),
        detector,
        BoxSam(),
    )

    output = tracker.process(_packet(0))

    assert output["target_valid"]
    assert output["bbox_cxcywh"][0] < 0.3


def test_sam_must_agree_before_target_is_published(tmp_path):
    detector = SequenceDetector([[_det([60, 45, 90, 80], 0.9)]])
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1), detector, OffsetBoxSam()
    )

    output = tracker.process(_packet(0))

    assert not output["target_valid"]
    assert output["target_instance_id"] == -1
    assert tracker.target_id == 0
    assert tracker.state == "ACQUIRE_PENDING"


def test_gpu_backends_are_not_called_outside_safe_slot(tmp_path):
    detector = SequenceDetector([[_det([65, 50, 90, 82])]])
    tracker = CausalApricotTracker(_config(tmp_path), detector, BoxSam())

    output = tracker.process(_packet(0, heavy=False))

    assert detector.calls == 0
    assert not output["target_valid"]
    assert output["latency_ms"]["producer_total"] >= 0


def test_gripper_self_mask_rejects_robot_candidate(tmp_path):
    detector = SequenceDetector(
        [[_det([105, 72, 158, 118]), _det([70, 62, 90, 86])]]
    )
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1), detector, BoxSam()
    )

    output = tracker.process(_packet(0))

    assert output["target_valid"]
    assert len(output["detector_candidates"]) == 1
    np.testing.assert_allclose(
        output["detector_candidates"][0]["bbox_cxcywh"][:2],
        [0.5, 74.0 / 120.0],
        atol=1e-5,
    )
    assert output["gripper_mask_contours"]


def test_close_edge_publishes_target_off_and_inhibits_until_reopen(tmp_path):
    detector = SequenceDetector([])
    producer = AsyncOnlineTargetProducer(
        _config(tmp_path), detector=detector, sam=BoxSam()
    )
    image = np.zeros((120, 160, 3), dtype=np.uint8)

    producer.notify_gripper(30.0)
    producer.notify_gripper(19.0)

    payload = __import__("json").loads(
        producer.config.snapshot_path.read_text(encoding="utf-8")
    )
    assert not payload["target_valid"]
    assert payload["reason"] == "gripper_close"
    assert not producer.submit(1, image)

    producer.notify_gripper(30.0)
    assert producer.submit(2, image)


def test_flow_projection_does_not_replace_authoritative_sam_anchor(tmp_path):
    detector = SequenceDetector([[ _det([60, 45, 90, 80]) ]])
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1, sam_interval_frames=100),
        detector,
        BoxSam(),
    )
    committed = tracker.process(_packet(0))
    assert committed["target_valid"]
    anchor = np.asarray(committed["anchor_bbox_cxcywh"])

    tracker.flow = FixedFlow([66, 48, 96, 83])
    projected = tracker.process(_packet(1, heavy=False))

    assert projected["target_valid"]
    assert projected["source"] == "optical_flow"
    np.testing.assert_allclose(projected["anchor_bbox_cxcywh"], anchor)
    assert not np.allclose(projected["bbox_cxcywh"], anchor)


def test_excessive_flow_expansion_fails_closed_without_moving_anchor(tmp_path):
    detector = SequenceDetector([[ _det([60, 45, 90, 80]) ]])
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1, sam_interval_frames=100),
        detector,
        BoxSam(),
    )
    committed = tracker.process(_packet(0))
    anchor_box = tracker.sam_anchor_box.copy()

    tracker.flow = FixedFlow([2, 2, 158, 118])
    rejected = tracker.process(_packet(1, heavy=False))

    assert not rejected["target_valid"]
    assert rejected["tracker_state"] == "LOST_GRACE"
    np.testing.assert_allclose(tracker.sam_anchor_box, anchor_box)
    np.testing.assert_allclose(committed["anchor_bbox_cxcywh"], rejected["anchor_bbox_cxcywh"])


def test_stale_authoritative_anchor_forces_target_off(tmp_path):
    detector = SequenceDetector([[ _det([60, 45, 90, 80]) ]])
    tracker = CausalApricotTracker(
        _config(
            tmp_path,
            acquisition_hits=1,
            sam_interval_frames=100,
            sam_anchor_max_age_s=0.05,
        ),
        detector,
        BoxSam(),
    )
    assert tracker.process(_packet(0))["target_valid"]

    stale = tracker.process(_packet(2, heavy=False))

    assert not stale["target_valid"]
    assert stale["tracker_state"] == "NO_TARGET"
    assert stale["source"] == "none"


def test_delayed_sam_result_becomes_new_anchor_and_is_projected_to_now(tmp_path):
    detector = SequenceDetector([[_det([60, 45, 90, 80])]])
    sam = DeferredBoxSam()
    tracker = CausalApricotTracker(
        _config(tmp_path, acquisition_hits=1, sam_interval_frames=100),
        detector,
        sam,
    )
    seeded = tracker.process(_packet(0))
    assert not seeded["target_valid"]
    assert seeded["tracker_state"] == "PRECOMMIT_SAM"
    assert seeded["anchor_source"] == "none"
    assert tracker.target_id == 0

    corrected = tracker.process(_packet(1, heavy=False))

    assert corrected["target_valid"]
    assert corrected["source"] == "sam2_async"
    assert corrected["anchor_source"] == "sam2"
    assert corrected["anchor_frame_step"] == 0
    np.testing.assert_allclose(
        corrected["bbox_cxcywh"], corrected["anchor_bbox_cxcywh"], atol=1e-5
    )
