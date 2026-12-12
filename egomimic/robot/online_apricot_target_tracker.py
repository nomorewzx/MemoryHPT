"""Causal online Apricot detector/tracker for target-conditioned rollout.

The producer consumes copies of wrist-camera frames from the rollout process.
It never blocks the robot control loop: a size-two overwrite queue feeds one
background worker.  SAM2 owns the persistent target identity and periodically
publishes an authoritative anchor.  CPU optical flow only projects that anchor
to newer camera frames; projected boxes are never fed back into SAM2 memory.
YOLO and SAM2 Tiny are allowed only in post-policy-query GPU slots.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np


# The 5080 Laptop runs HPT and the sidecar on one GPU. Concurrent kernels made
# SAM2 stretch from tens of milliseconds to over a second and doubled HPT query
# latency. A short, process-local time-slice lock keeps each inference burst at
# its standalone latency. Heavy tracker work is additionally restricted to the
# post-query window, so HPT does not queue behind it at the next query.
GPU_INFERENCE_LOCK = threading.Lock()


# Normalized polygons for the two jaws/links visible in the Pingti wrist
# camera.  Keeping these coordinates normalized makes the mask independent of
# the configured capture resolution.  The overlay recorder exposes the mask so
# it can be checked and refined from the next real rollout.
PINGTI_WRIST_GRIPPER_POLYGONS: tuple[tuple[tuple[float, float], ...], ...] = (
    (
        (0.06, 1.00),
        (0.09, 0.82),
        (0.17, 0.57),
        (0.25, 0.53),
        (0.30, 0.72),
        (0.37, 1.00),
    ),
    (
        (0.49, 1.00),
        (0.57, 0.76),
        (0.66, 0.49),
        (0.75, 0.46),
        (0.82, 0.68),
        (1.00, 0.78),
        (1.00, 1.00),
    ),
)


def _clip_xyxy(box: np.ndarray, width: int, height: int) -> np.ndarray:
    result = np.asarray(box, dtype=np.float32).copy()
    result[[0, 2]] = np.clip(result[[0, 2]], 0, max(0, width - 1))
    result[[1, 3]] = np.clip(result[[1, 3]], 0, max(0, height - 1))
    return result


def _valid_xyxy(box: np.ndarray | None, width: int, height: int) -> bool:
    if box is None:
        return False
    value = np.asarray(box, dtype=np.float32)
    return bool(
        value.shape == (4,)
        and np.all(np.isfinite(value))
        and value[2] - value[0] >= 3
        and value[3] - value[1] >= 3
        and value[0] < width
        and value[1] < height
        and value[2] > 0
        and value[3] > 0
    )


def _xyxy_to_cxcywh_normalized(
    box: np.ndarray, width: int, height: int
) -> np.ndarray:
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float32)
    return np.asarray(
        [
            (x1 + x2) / (2.0 * width),
            (y1 + y2) / (2.0 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        ],
        dtype=np.float32,
    )


def _cxcywh_to_xyxy_normalized(box: np.ndarray) -> np.ndarray:
    cx, cy, width, height = np.asarray(box, dtype=np.float32)
    return np.asarray(
        [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
        dtype=np.float32,
    )


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - intersection
    return 0.0 if union <= 0 else intersection / union


def _mask_box(mask: np.ndarray) -> np.ndarray | None:
    rows, columns = np.where(np.asarray(mask, dtype=bool))
    if len(columns) == 0:
        return None
    return np.asarray(
        [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1],
        dtype=np.float32,
    )


def _mask_contours(mask: np.ndarray, max_points: int = 80) -> list[list[list[float]]]:
    height, width = mask.shape
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = max(1.0, 0.005 * cv2.arcLength(contour, True))
    points = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, max_points).astype(int)
        points = points[indices]
    return [
        [[float(x) / width, float(y) / height] for x, y in points.tolist()]
    ]


def _normalized_polygon_mask(
    height: int,
    width: int,
    polygons: tuple[tuple[tuple[float, float], ...], ...],
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    scale = np.asarray([max(0, width - 1), max(0, height - 1)], dtype=np.float32)
    points = [
        np.round(np.asarray(polygon, dtype=np.float32) * scale).astype(np.int32)
        for polygon in polygons
        if len(polygon) >= 3
    ]
    if points:
        cv2.fillPoly(mask, points, 1)
    return mask.astype(bool)


def _box_mask_overlap(box: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of a box covered by a binary self-mask."""
    height, width = mask.shape
    clipped = _clip_xyxy(box, width, height)
    x1, y1 = np.floor(clipped[:2]).astype(int)
    x2, y2 = np.ceil(clipped[2:]).astype(int)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].mean())


def _foreground_mask_overlap(foreground: np.ndarray, self_mask: np.ndarray) -> float:
    """Fraction of a SAM foreground mask occupied by the robot itself."""
    foreground = np.asarray(foreground, dtype=bool)
    if foreground.shape != self_mask.shape:
        return 0.0
    area = int(foreground.sum())
    if area <= 0:
        return 0.0
    return float(np.logical_and(foreground, self_mask).sum() / area)


@dataclass(frozen=True)
class Detection:
    bbox_xyxy: np.ndarray
    score: float
    label: str


@dataclass
class CandidateTracklet:
    """Short-lived detector identity used only before target commitment."""

    track_id: int
    bbox_xyxy: np.ndarray
    label: str
    score_ema: float
    hits: int
    misses: int
    first_step: int
    last_step: int
    area_history: deque[float]
    distance_history: deque[float]


@dataclass(frozen=True)
class OnlineTrackerConfig:
    snapshot_path: Path
    yolo_model: Path
    sam2_checkpoint: Path
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    sam2_image_size: int = 512
    device: str = "cpu"
    detector_device: str = "cpu"
    detector_image_size: int = 640
    detector_confidence: float = 0.05
    detector_interval_frames: int = 5
    sam_interval_frames: int = 6
    sam_session_frames: int = 48
    sam_anchor_max_age_s: float = 0.30
    flow_history_frames: int = 32
    flow_max_area_ratio: float = 2.50
    flow_max_dimension_ratio: float = 1.80
    acquisition_hits: int = 3
    acquisition_margin: float = 0.08
    acquisition_iou: float = 0.25
    acquisition_max_misses: int = 1
    selection_geometry_weight: float = 0.25
    selection_confidence_weight: float = 0.75
    precommit_sam_iou: float = 0.30
    precommit_sam_center_distance: float = 0.12
    precommit_sam_min_area_ratio: float = 0.40
    precommit_sam_max_area_ratio: float = 2.50
    precommit_sam_timeout_s: float = 0.50
    reacquire_iou: float = 0.30
    lost_grace_s: float = 0.35
    maximum_box_area: float = 0.30
    gripper_x: float = 0.50
    gripper_y: float = 0.72
    gripper_close_threshold: float = 20.0
    gripper_open_threshold: float = 28.0
    gripper_self_mask_enabled: bool = True
    gripper_candidate_overlap: float = 0.45
    gripper_track_overlap: float = 0.55
    gripper_mask_polygons: tuple[tuple[tuple[float, float], ...], ...] = (
        PINGTI_WRIST_GRIPPER_POLYGONS
    )
    query_frequency: int = 8
    gpu_slot_phases: tuple[int, ...] = (1, 2, 3)
    queue_size: int = 2


class DetectorBackend(Protocol):
    def detect(self, image_rgb: np.ndarray) -> list[Detection]: ...


class SamBackend(Protocol):
    def seed(self, image_rgb: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray | None: ...

    def track(self, image_rgb: np.ndarray) -> np.ndarray | None: ...

    def reset(self) -> None: ...


class YoloWorldApricotDetector:
    """YOLO proposal generator; confidence never decides identity alone.

    Legacy rollouts use a YOLO-World COCO checkpoint (apple/orange proposals),
    while the scene-specific detector is a regular one-class YOLO checkpoint
    whose native label is ``apricot``.  Load each checkpoint with the matching
    Ultralytics frontend and derive the accepted labels from its class names.
    """

    def __init__(self, config: OnlineTrackerConfig) -> None:
        import torch
        from ultralytics import YOLO, YOLOWorld

        if not config.yolo_model.is_file():
            raise FileNotFoundError(config.yolo_model)
        self.config = config
        self.torch = torch
        self.stream = (
            torch.cuda.Stream(device=config.detector_device, priority=0)
            if config.detector_device.startswith("cuda")
            else None
        )
        model_path = str(config.yolo_model)
        if "world" in config.yolo_model.stem.lower():
            self.model = YOLOWorld(model_path)
        else:
            self.model = YOLO(model_path)

        native_names = set(self.model.names.values())
        if "apricot" in native_names or len(native_names) == 1:
            # Ultralytics exports a single-class checkpoint trained with
            # ``single_cls=True`` as class ``item`` even when data.yaml names
            # that class ``apricot``.  A one-class checkpoint supplied via the
            # explicit rollout argument is therefore the apricot detector.
            self.accepted_labels = native_names
        else:
            # Keep the legacy checkpoint's native COCO embeddings. The
            # annotation pipeline was validated with its apple/orange classes;
            # replacing them with fresh open-vocabulary prompts reduced recall.
            self.accepted_labels = native_names & {"apple", "orange"}
        if not self.accepted_labels:
            raise ValueError(
                "YOLO checkpoint must expose an 'apricot' class or the legacy "
                f"'apple'/'orange' classes; got {sorted(native_names)}"
            )

    def detect(self, image_rgb: np.ndarray) -> list[Detection]:
        # Ultralytics interprets NumPy arrays as OpenCV BGR. The rollout camera
        # contract is RGB, so convert explicitly to match path-based annotation.
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        stream_context = (
            self.torch.cuda.stream(self.stream)
            if self.stream is not None
            else nullcontext()
        )
        lock_context = GPU_INFERENCE_LOCK if self.stream is not None else nullcontext()
        with lock_context, stream_context:
            result = self.model.predict(
                image_bgr,
                device=self.config.detector_device,
                imgsz=self.config.detector_image_size,
                conf=self.config.detector_confidence,
                verbose=False,
            )[0]
        detections: list[Detection] = []
        if result.boxes is None:
            return detections
        for bbox, score, class_id in zip(
            result.boxes.xyxy.detach().cpu().numpy(),
            result.boxes.conf.detach().cpu().numpy(),
            result.boxes.cls.detach().cpu().numpy(),
        ):
            label = str(result.names[int(class_id)])
            if label not in self.accepted_labels:
                continue
            detections.append(
                Detection(
                    bbox_xyxy=np.asarray(bbox, dtype=np.float32),
                    score=float(score),
                    label=label,
                )
            )
        return detections

    def warmup(self, shape: tuple[int, int, int] = (480, 640, 3)) -> None:
        self.detect(np.zeros(shape, dtype=np.uint8))


class StreamingSam2Tiny:
    """Incremental SAM2 video memory without writing live frames to disk."""

    def __init__(self, config: OnlineTrackerConfig) -> None:
        import torch

        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ModuleNotFoundError as exc:
            if exc.name != "sam2":
                raise
            raise ImportError(
                "Online target tracking requires SAM2 in the active Python "
                "environment. See docs/installation.md; no external source "
                "directory is added to sys.path automatically."
            ) from exc

        if not config.sam2_checkpoint.is_file():
            raise FileNotFoundError(config.sam2_checkpoint)
        if not torch.cuda.is_available() and config.device.startswith("cuda"):
            raise RuntimeError("Online SAM2 requested CUDA but CUDA is unavailable")
        self.torch = torch
        self.device = torch.device(config.device)
        self.predictor = build_sam2_video_predictor(
            config.sam2_config,
            str(config.sam2_checkpoint),
            device=config.device,
            hydra_overrides_extra=[f"++model.image_size={int(config.sam2_image_size)}"],
            vos_optimized=False,
        )
        self.stream = (
            torch.cuda.Stream(device=self.device, priority=0)
            if self.device.type == "cuda"
            else None
        )
        self.maximum_frames = int(config.sam_session_frames)
        self.state: dict[str, Any] | None = None
        self.frame_count = 0
        self.last_box: np.ndarray | None = None

    def _tensor(self, image_rgb: np.ndarray):
        image_size = int(self.predictor.image_size)
        resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        tensor = self.torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1)
        tensor = tensor.to(dtype=self.torch.float32).div_(255.0)
        mean = self.torch.tensor((0.485, 0.456, 0.406), dtype=self.torch.float32)[:, None, None]
        std = self.torch.tensor((0.229, 0.224, 0.225), dtype=self.torch.float32)[:, None, None]
        return ((tensor - mean) / std).contiguous()

    def _new_state(self, image_rgb: np.ndarray) -> dict[str, Any]:
        height, width = image_rgb.shape[:2]
        state: dict[str, Any] = {
            "images": self._tensor(image_rgb)[None],
            "num_frames": 1,
            "offload_video_to_cpu": True,
            "offload_state_to_cpu": False,
            "video_height": height,
            "video_width": width,
            "device": self.device,
            "storage_device": self.device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "frames_tracked_per_obj": {},
        }
        self.predictor._get_image_feature(state, frame_idx=0, batch_size=1)
        return state

    def _autocast(self):
        return self.torch.autocast(
            self.device.type,
            dtype=self.torch.bfloat16,
            enabled=self.device.type == "cuda",
        )

    def _stream_context(self):
        return (
            self.torch.cuda.stream(self.stream)
            if self.stream is not None
            else nullcontext()
        )

    def seed(self, image_rgb: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray | None:
        self.reset()
        self.last_box = np.asarray(bbox_xyxy, dtype=np.float32).copy()
        with (
            GPU_INFERENCE_LOCK,
            self._stream_context(),
            self.torch.inference_mode(),
            self._autocast(),
        ):
            self.state = self._new_state(image_rgb)
            _, _, logits = self.predictor.add_new_points_or_box(
                self.state,
                frame_idx=0,
                obj_id=1,
                box=self.last_box,
            )
            # Consolidate the seed into SAM2 memory for the next causal frame.
            logits = self._propagate_one(0)
        self.frame_count = 1
        return (logits[0, 0] > 0).detach().cpu().numpy()

    def track(self, image_rgb: np.ndarray) -> np.ndarray | None:
        if self.state is None or self.last_box is None:
            return None
        if self.frame_count >= self.maximum_frames:
            return self.seed(image_rgb, self.last_box)
        tensor = self._tensor(image_rgb)[None]
        self.state["images"] = self.torch.cat((self.state["images"], tensor), dim=0)
        frame_index = int(self.state["num_frames"])
        self.state["num_frames"] = frame_index + 1
        with (
            GPU_INFERENCE_LOCK,
            self._stream_context(),
            self.torch.inference_mode(),
            self._autocast(),
        ):
            logits = self._propagate_one(frame_index)
        mask = (logits[0, 0] > 0).detach().cpu().numpy()
        box = _mask_box(mask)
        if box is not None:
            self.last_box = box
        self.frame_count += 1
        return mask

    def _propagate_one(self, frame_index: int):
        """Run one causal SAM2 frame without tqdm/generator overhead."""
        assert self.state is not None
        self.predictor.propagate_in_video_preflight(self.state)
        object_output = self.state["output_dict_per_obj"][0]
        if frame_index in object_output["cond_frame_outputs"]:
            current_output = object_output["cond_frame_outputs"][frame_index]
            logits = current_output["pred_masks"].to(
                self.state["device"], non_blocking=True
            )
        else:
            current_output, logits = self.predictor._run_single_frame_inference(
                inference_state=self.state,
                output_dict=object_output,
                frame_idx=frame_index,
                batch_size=1,
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
            )
            object_output["non_cond_frame_outputs"][frame_index] = current_output
        self.state["frames_tracked_per_obj"][0][frame_index] = {"reverse": False}
        _, video_logits = self.predictor._get_orig_video_res_output(self.state, logits)
        return video_logits

    def reset(self) -> None:
        self.state = None
        self.frame_count = 0
        self.last_box = None

    def warmup(self, shape: tuple[int, int, int] = (480, 640, 3)) -> None:
        image = np.zeros(shape, dtype=np.uint8)
        height, width = shape[:2]
        box = np.asarray(
            [0.4 * width, 0.35 * height, 0.6 * width, 0.65 * height],
            dtype=np.float32,
        )
        self.seed(image, box)
        self.track(image)
        self.reset()


@dataclass(frozen=True)
class DeferredSamResult:
    generation: int
    step: int
    timestamp_ns: int
    mask: np.ndarray | None
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True)
class _SamCommand:
    kind: str
    generation: int
    step: int
    timestamp_ns: int
    image_rgb: np.ndarray
    bbox_xyxy: np.ndarray | None


class AsyncSam2Tiny:
    """Run CPU SAM2 memory updates without blocking optical-flow publication."""

    deferred = True

    def __init__(self, backend: StreamingSam2Tiny) -> None:
        self.backend = backend
        self.commands: queue.Queue[_SamCommand | None] = queue.Queue(maxsize=1)
        self.results: queue.Queue[DeferredSamResult] = queue.Queue(maxsize=2)
        self.thread: threading.Thread | None = None
        self.generation = 0
        self.context_step = -1
        self.context_timestamp_ns = 0
        self.last_submit_accepted = False
        self.requests_submitted = 0
        self.requests_dropped = 0
        self.results_completed = 0

    def warmup(self, shape: tuple[int, int, int] = (480, 640, 3)) -> None:
        self.backend.warmup(shape)

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(
            target=self._worker, name="async-sam2-tiny-cpu", daemon=True
        )
        self.thread.start()

    def close(self) -> None:
        if self.thread is None:
            return
        try:
            self.commands.put_nowait(None)
        except queue.Full:
            try:
                _ = self.commands.get_nowait()
            except queue.Empty:
                pass
            self.commands.put_nowait(None)
        self.thread.join(timeout=10.0)
        self.thread = None

    def set_frame_context(self, step: int, timestamp_ns: int) -> None:
        self.context_step = int(step)
        self.context_timestamp_ns = int(timestamp_ns)

    def seed(self, image_rgb: np.ndarray, bbox_xyxy: np.ndarray) -> None:
        self.generation += 1
        self._clear_commands()
        self.last_submit_accepted = self._submit(
            _SamCommand(
                "seed",
                self.generation,
                self.context_step,
                self.context_timestamp_ns,
                np.ascontiguousarray(image_rgb).copy(),
                np.asarray(bbox_xyxy, dtype=np.float32).copy(),
            )
        )
        return None

    def track(self, image_rgb: np.ndarray) -> None:
        self.last_submit_accepted = self._submit(
            _SamCommand(
                "track",
                self.generation,
                self.context_step,
                self.context_timestamp_ns,
                np.ascontiguousarray(image_rgb).copy(),
                None,
            )
        )
        return None

    def reset(self) -> None:
        self.generation += 1
        self.last_submit_accepted = False
        self._clear_commands()
        while True:
            try:
                self.results.get_nowait()
            except queue.Empty:
                break

    def poll(self) -> DeferredSamResult | None:
        latest = None
        while True:
            try:
                candidate = self.results.get_nowait()
            except queue.Empty:
                break
            if candidate.generation == self.generation:
                latest = candidate
        return latest

    def _submit(self, command: _SamCommand) -> bool:
        try:
            self.commands.put_nowait(command)
            self.requests_submitted += 1
            return True
        except queue.Full:
            self.requests_dropped += 1
            return False

    def _clear_commands(self) -> None:
        while True:
            try:
                self.commands.get_nowait()
            except queue.Empty:
                break

    def _worker(self) -> None:
        backend_generation = -1
        while True:
            command = self.commands.get()
            if command is None:
                self.commands.task_done()
                break
            started = time.perf_counter()
            error = None
            mask = None
            try:
                if command.generation != backend_generation:
                    self.backend.reset()
                    backend_generation = command.generation
                if command.kind == "seed":
                    assert command.bbox_xyxy is not None
                    mask = self.backend.seed(command.image_rgb, command.bbox_xyxy)
                else:
                    mask = self.backend.track(command.image_rgb)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self.backend.reset()
            result = DeferredSamResult(
                generation=command.generation,
                step=command.step,
                timestamp_ns=command.timestamp_ns,
                mask=mask,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                error=error,
            )
            try:
                self.results.put_nowait(result)
            except queue.Full:
                try:
                    _ = self.results.get_nowait()
                    self.results.put_nowait(result)
                except queue.Empty:
                    pass
            self.results_completed += 1
            self.commands.task_done()

    def summary(self) -> dict[str, int]:
        return {
            "requests_submitted": self.requests_submitted,
            "requests_dropped": self.requests_dropped,
            "results_completed": self.results_completed,
        }


class LKBoxTracker:
    """CPU sparse optical flow with forward/backward and RANSAC checks."""

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.box: np.ndarray | None = None
        self.points = np.empty((0, 1, 2), dtype=np.float32)

    @staticmethod
    def _features(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
        height, width = gray.shape
        x1, y1, x2, y2 = box
        margin_x, margin_y = 0.08 * (x2 - x1), 0.08 * (y2 - y1)
        left, right = max(0, int(x1 + margin_x)), min(width, int(x2 - margin_x))
        top, bottom = max(0, int(y1 + margin_y)), min(height, int(y2 - margin_y))
        mask = np.zeros_like(gray, dtype=np.uint8)
        if right > left and bottom > top:
            mask[top:bottom, left:right] = 255
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=80,
            qualityLevel=0.005,
            minDistance=3,
            blockSize=5,
            mask=mask,
        )
        return (
            np.empty((0, 1, 2), dtype=np.float32)
            if points is None
            else points.astype(np.float32)
        )

    def seed(self, image_rgb: np.ndarray, box: np.ndarray) -> None:
        self.previous = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        height, width = self.previous.shape
        self.box = _clip_xyxy(box, width, height)
        self.points = self._features(self.previous, self.box)

    def reset(self) -> None:
        self.previous = None
        self.box = None
        self.points = np.empty((0, 1, 2), dtype=np.float32)

    def update(self, image_rgb: np.ndarray) -> np.ndarray | None:
        current = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        if self.previous is None or self.box is None or len(self.points) < 3:
            self.previous = current
            return None
        next_points, forward, _ = cv2.calcOpticalFlowPyrLK(
            self.previous,
            current,
            self.points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if next_points is None or forward is None:
            self.previous = current
            return None
        back_points, backward, _ = cv2.calcOpticalFlowPyrLK(
            current,
            self.previous,
            next_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if back_points is None or backward is None:
            self.previous = current
            return None
        error = np.linalg.norm(self.points - back_points, axis=2).reshape(-1)
        valid = (
            forward.reshape(-1).astype(bool)
            & backward.reshape(-1).astype(bool)
            & np.isfinite(error)
            & (error <= 1.5)
        )
        old = self.points.reshape(-1, 2)[valid]
        new = next_points.reshape(-1, 2)[valid]
        if len(old) < 3:
            self.points = new.reshape(-1, 1, 2).astype(np.float32)
            self.previous = current
            return None
        transform, inliers = cv2.estimateAffinePartial2D(
            old,
            new,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=300,
            confidence=0.99,
        )
        if transform is None or inliers is None or int(inliers.sum()) < 3:
            self.previous = current
            return None
        x1, y1, x2, y2 = self.box
        corners = np.asarray([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], np.float32)
        moved = cv2.transform(corners, transform).reshape(-1, 2)
        box = np.asarray(
            [moved[:, 0].min(), moved[:, 1].min(), moved[:, 0].max(), moved[:, 1].max()],
            dtype=np.float32,
        )
        height, width = current.shape
        box = _clip_xyxy(box, width, height)
        self.box = box
        tracked = new[inliers.reshape(-1).astype(bool)].reshape(-1, 1, 2).astype(np.float32)
        refreshed = self._features(current, box)
        self.points = refreshed if len(refreshed) >= 6 else tracked
        self.previous = current
        return box


@dataclass(frozen=True)
class FramePacket:
    step: int
    timestamp_ns: int
    image_rgb: np.ndarray
    heavy_allowed: bool


class CausalApricotTracker:
    """Four-state, same-instance target commitment state machine."""

    def __init__(
        self,
        config: OnlineTrackerConfig,
        detector: DetectorBackend,
        sam: SamBackend,
    ) -> None:
        self.config = config
        self.detector = detector
        self.sam = sam
        self.flow = LKBoxTracker()
        self.state = "NO_TARGET"
        self.target_id = 0
        # ``target_box`` is the current-frame projection consumed by HPT.
        # ``sam_anchor_*`` is the last authoritative YOLO/SAM measurement and
        # is never replaced by an optical-flow-only result.
        self.target_box: np.ndarray | None = None
        self.sam_anchor_box: np.ndarray | None = None
        self.sam_anchor_step: int | None = None
        self.sam_anchor_timestamp_ns: int | None = None
        self.anchor_source = "none"
        self.flow_reference_box: np.ndarray | None = None
        self.last_measurement_ns: int | None = None
        self.last_output_ns: int | None = None
        self.last_output_box: np.ndarray | None = None
        self.velocity = np.zeros(4, dtype=np.float32)
        self.pending_box: np.ndarray | None = None
        self.pending_hits = 0
        self.pending_history: deque[tuple[float, float]] = deque(maxlen=8)
        self.candidate_tracklets: dict[int, CandidateTracklet] = {}
        self.next_candidate_track_id = 1
        self.precommit_track_id: int | None = None
        self.precommit_box: np.ndarray | None = None
        self.precommit_timestamp_ns: int | None = None
        self.last_detector_step = -10**9
        self.last_sam_step = -10**9
        self.mask_contours: list[list[list[float]]] = []
        self.box_history: OrderedDict[int, np.ndarray] = OrderedDict()
        self.frame_history: OrderedDict[int, tuple[int, np.ndarray]] = OrderedDict()
        self.latest_candidates: list[dict[str, Any]] = []
        self.latency_ms: dict[str, float] = {}
        self.sam_corrected_this_frame = False
        self.anchor_updated_this_frame = False
        self._gripper_masks: dict[tuple[int, int], np.ndarray] = {}

    def reset(self) -> None:
        self.state = "NO_TARGET"
        self.target_box = None
        self.sam_anchor_box = None
        self.sam_anchor_step = None
        self.sam_anchor_timestamp_ns = None
        self.anchor_source = "none"
        self.flow_reference_box = None
        self.last_measurement_ns = None
        self.last_output_ns = None
        self.last_output_box = None
        self.velocity.fill(0)
        self.pending_box = None
        self.pending_hits = 0
        self.pending_history.clear()
        self.candidate_tracklets.clear()
        self.precommit_track_id = None
        self.precommit_box = None
        self.precommit_timestamp_ns = None
        self.mask_contours = []
        self.sam_corrected_this_frame = False
        self.anchor_updated_this_frame = False
        self.box_history.clear()
        self.frame_history.clear()
        self.flow.reset()
        self.sam.reset()

    def _candidate_score(self, detection: Detection, width: int, height: int) -> float:
        normalized = _xyxy_to_cxcywh_normalized(detection.bbox_xyxy, width, height)
        distance = math.hypot(
            (float(normalized[0]) - self.config.gripper_x) / 0.40,
            (float(normalized[1]) - self.config.gripper_y) / 0.50,
        )
        geometry = math.exp(-0.5 * distance * distance)
        geometry_weight = max(0.0, float(self.config.selection_geometry_weight))
        confidence_weight = max(0.0, float(self.config.selection_confidence_weight))
        total_weight = max(1e-6, geometry_weight + confidence_weight)
        confidence = min(1.0, float(detection.score) / 0.7)
        return (geometry_weight * geometry + confidence_weight * confidence) / total_weight

    def _gripper_mask(self, width: int, height: int) -> np.ndarray:
        key = (height, width)
        mask = self._gripper_masks.get(key)
        if mask is None:
            mask = _normalized_polygon_mask(
                height, width, self.config.gripper_mask_polygons
            )
            self._gripper_masks[key] = mask
        return mask

    def _box_hits_gripper(
        self,
        box: np.ndarray,
        width: int,
        height: int,
        *,
        threshold: float | None = None,
    ) -> bool:
        if not self.config.gripper_self_mask_enabled:
            return False
        overlap = _box_mask_overlap(box, self._gripper_mask(width, height))
        cutoff = (
            self.config.gripper_candidate_overlap
            if threshold is None
            else float(threshold)
        )
        return overlap >= cutoff

    def _sam_hits_gripper(self, mask: np.ndarray) -> bool:
        if not self.config.gripper_self_mask_enabled:
            return False
        height, width = mask.shape
        overlap = _foreground_mask_overlap(mask, self._gripper_mask(width, height))
        return overlap >= self.config.gripper_track_overlap

    def _filter_detections(
        self, detections: list[Detection], width: int, height: int
    ) -> list[Detection]:
        result: list[Detection] = []
        for detection in detections:
            box = _clip_xyxy(detection.bbox_xyxy, width, height)
            normalized = _xyxy_to_cxcywh_normalized(box, width, height)
            area = float(normalized[2] * normalized[3])
            if (
                _valid_xyxy(box, width, height)
                and 0.0002 <= area <= self.config.maximum_box_area
                and 0.05 <= float(normalized[0]) <= 0.95
                and 0.08 <= float(normalized[1]) <= 0.98
                and not self._box_hits_gripper(box, width, height)
            ):
                result.append(Detection(box, detection.score, detection.label))
        return result

    def _detect(self, packet: FramePacket) -> list[Detection]:
        started = time.perf_counter()
        raw = self.detector.detect(packet.image_rgb)
        self.latency_ms["detector"] = (time.perf_counter() - started) * 1000.0
        height, width = packet.image_rgb.shape[:2]
        detections = self._filter_detections(raw, width, height)
        ranked = sorted(
            detections,
            key=lambda item: self._candidate_score(item, width, height),
            reverse=True,
        )
        self.last_detector_step = packet.step
        return ranked

    def _update_candidate_tracklets(
        self, detections: list[Detection], packet: FramePacket
    ) -> list[CandidateTracklet]:
        """Associate detector boxes over a short window without publishing a target.

        Association is deliberately detector-only. SAM2 is used as an independent
        spatial-consistency check once a tracklet has accumulated enough hits.
        """
        height, width = packet.image_rgb.shape[:2]
        unmatched_tracks = set(self.candidate_tracklets)
        unmatched_detections = set(range(len(detections)))
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self.candidate_tracklets.items():
            for detection_index, detection in enumerate(detections):
                overlap = _iou(track.bbox_xyxy, detection.bbox_xyxy)
                if overlap >= self.config.acquisition_iou:
                    pairs.append((overlap, track_id, detection_index))
        for _, track_id, detection_index in sorted(pairs, reverse=True):
            if track_id not in unmatched_tracks or detection_index not in unmatched_detections:
                continue
            detection = detections[detection_index]
            track = self.candidate_tracklets[track_id]
            normalized = _xyxy_to_cxcywh_normalized(
                detection.bbox_xyxy, width, height
            )
            track.bbox_xyxy = detection.bbox_xyxy.copy()
            track.label = detection.label
            track.score_ema = 0.65 * track.score_ema + 0.35 * float(detection.score)
            track.hits += 1
            track.misses = 0
            track.last_step = packet.step
            track.area_history.append(float(normalized[2] * normalized[3]))
            track.distance_history.append(
                math.hypot(
                    float(normalized[0]) - self.config.gripper_x,
                    float(normalized[1]) - self.config.gripper_y,
                )
            )
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(detection_index)

        for track_id in unmatched_tracks:
            self.candidate_tracklets[track_id].misses += 1
        for track_id in list(self.candidate_tracklets):
            if (
                self.candidate_tracklets[track_id].misses
                > self.config.acquisition_max_misses
            ):
                del self.candidate_tracklets[track_id]

        for detection_index in sorted(unmatched_detections):
            detection = detections[detection_index]
            normalized = _xyxy_to_cxcywh_normalized(
                detection.bbox_xyxy, width, height
            )
            track_id = self.next_candidate_track_id
            self.next_candidate_track_id += 1
            self.candidate_tracklets[track_id] = CandidateTracklet(
                track_id=track_id,
                bbox_xyxy=detection.bbox_xyxy.copy(),
                label=detection.label,
                score_ema=float(detection.score),
                hits=1,
                misses=0,
                first_step=packet.step,
                last_step=packet.step,
                area_history=deque(
                    [float(normalized[2] * normalized[3])], maxlen=8
                ),
                distance_history=deque(
                    [
                        math.hypot(
                            float(normalized[0]) - self.config.gripper_x,
                            float(normalized[1]) - self.config.gripper_y,
                        )
                    ],
                    maxlen=8,
                ),
            )

        current = [
            track
            for track in self.candidate_tracklets.values()
            if track.last_step == packet.step
        ]
        current.sort(
            key=lambda track: self._candidate_score(
                Detection(track.bbox_xyxy, track.score_ema, track.label), width, height
            ),
            reverse=True,
        )
        self.latest_candidates = []
        for track in current:
            normalized = _xyxy_to_cxcywh_normalized(
                track.bbox_xyxy, width, height
            )
            self.latest_candidates.append(
                {
                    "candidate_id": f"tracklet-{track.track_id}",
                    "bbox_cxcywh": normalized.tolist(),
                    "score": float(track.score_ema),
                    "selection_score": self._candidate_score(
                        Detection(track.bbox_xyxy, track.score_ema, track.label),
                        width,
                        height,
                    ),
                    "hits": int(track.hits),
                    "misses": int(track.misses),
                    "label": track.label,
                    "selected": False,
                }
            )
        return current

    def _update_pending(
        self, detections: list[Detection], packet: FramePacket
    ) -> CandidateTracklet | None:
        tracklets = self._update_candidate_tracklets(detections, packet)
        if not tracklets:
            self.state = "ACQUIRE_PENDING" if self.candidate_tracklets else "NO_TARGET"
            return None
        height, width = packet.image_rgb.shape[:2]
        eligible = [
            track for track in tracklets if track.hits >= self.config.acquisition_hits
        ]
        if not eligible:
            self.state = "ACQUIRE_PENDING"
            return None
        scored = [
            self._candidate_score(
                Detection(track.bbox_xyxy, track.score_ema, track.label), width, height
            )
            for track in eligible
        ]
        margin = scored[0] - (scored[1] if len(scored) > 1 else 0.0)
        best = eligible[0]
        if len(eligible) > 1 and margin < self.config.acquisition_margin:
            self.state = "ACQUIRE_PENDING"
            return None
        self.pending_box = best.bbox_xyxy.copy()
        self.pending_hits = best.hits
        self.pending_history = deque(
            zip(best.area_history, best.distance_history), maxlen=8
        )
        for candidate in self.latest_candidates:
            candidate["selected"] = candidate["candidate_id"] == f"tracklet-{best.track_id}"
        return best

    def _update_velocity(self, box: np.ndarray, timestamp_ns: int, width: int, height: int) -> None:
        current = _xyxy_to_cxcywh_normalized(box, width, height)
        if self.last_output_ns is not None and self.last_output_box is not None:
            delta_s = max(1e-3, (timestamp_ns - self.last_output_ns) / 1e9)
            measured = (current - self.last_output_box) / delta_s
            self.velocity = 0.65 * self.velocity + 0.35 * measured
        else:
            self.velocity.fill(0)
        self.last_output_box = current
        self.last_output_ns = timestamp_ns

    def _remember_frame(self, packet: FramePacket) -> None:
        self.frame_history[packet.step] = (
            int(packet.timestamp_ns),
            np.ascontiguousarray(packet.image_rgb).copy(),
        )
        while len(self.frame_history) > max(2, int(self.config.flow_history_frames)):
            self.frame_history.popitem(last=False)

    @staticmethod
    def _box_dimensions(box: np.ndarray) -> np.ndarray:
        value = np.asarray(box, dtype=np.float32)
        return np.maximum(value[2:] - value[:2], 1e-4)

    @classmethod
    def _box_area_fraction(cls, box: np.ndarray, width: int, height: int) -> float:
        dimensions = cls._box_dimensions(box)
        return float(np.prod(dimensions) / max(1.0, float(width * height)))

    def _projection_is_sane(self, box: np.ndarray, reference: np.ndarray) -> bool:
        current_dimensions = self._box_dimensions(box)
        reference_dimensions = self._box_dimensions(reference)
        dimension_ratio = current_dimensions / reference_dimensions
        area_ratio = float(np.prod(dimension_ratio))
        limit = float(self.config.flow_max_dimension_ratio)
        return bool(
            np.all(np.isfinite(dimension_ratio))
            and 1.0 / limit <= float(dimension_ratio.min())
            and float(dimension_ratio.max()) <= limit
            and 1.0 / float(self.config.flow_max_area_ratio)
            <= area_ratio
            <= float(self.config.flow_max_area_ratio)
        )

    def _set_authoritative_anchor(
        self,
        *,
        source_box: np.ndarray,
        projected_box: np.ndarray,
        source_step: int,
        source_timestamp_ns: int,
        current_packet: FramePacket,
        source: str,
    ) -> None:
        """Install a YOLO/SAM measurement without making flow authoritative."""
        height, width = current_packet.image_rgb.shape[:2]
        self.sam_anchor_box = _clip_xyxy(source_box, width, height)
        self.sam_anchor_step = int(source_step)
        self.sam_anchor_timestamp_ns = int(source_timestamp_ns)
        self.anchor_source = str(source)
        self.target_box = _clip_xyxy(projected_box, width, height)
        self.flow_reference_box = self.target_box.copy()
        self.flow.seed(current_packet.image_rgb, self.target_box)
        self.last_measurement_ns = current_packet.timestamp_ns
        self.state = "COMMITTED"
        self.anchor_updated_this_frame = True

    def _project_measurement_to_packet(
        self,
        source_step: int,
        source_box: np.ndarray,
        packet: FramePacket,
    ) -> np.ndarray | None:
        """Warp a delayed authoritative box through cached adjacent frames."""
        if source_step == packet.step:
            return source_box.copy()
        source_entry = self.frame_history.get(int(source_step))
        if source_entry is None:
            return None
        projector = LKBoxTracker()
        projector.seed(source_entry[1], source_box)
        projected: np.ndarray | None = source_box.copy()
        advanced = False
        for step, (_, image_rgb) in self.frame_history.items():
            if step <= source_step or step > packet.step:
                continue
            projected = projector.update(image_rgb)
            if projected is None:
                return None
            advanced = True
        return projected if advanced else None

    @staticmethod
    def _warp_mask_contours(
        mask: np.ndarray,
        source_box: np.ndarray,
        projected_box: np.ndarray,
        width: int,
        height: int,
    ) -> list[list[list[float]]]:
        source = _xyxy_to_cxcywh_normalized(source_box, width, height)
        projected = _xyxy_to_cxcywh_normalized(projected_box, width, height)
        warped_contours: list[list[list[float]]] = []
        for contour in _mask_contours(mask):
            points = np.asarray(contour, dtype=np.float32)
            relative = (points - source[:2]) / np.maximum(source[2:], 1e-4)
            warped = projected[:2] + relative * projected[2:]
            warped_contours.append(np.clip(warped, 0.0, 1.0).astype(float).tolist())
        return warped_contours

    def _sam_seed(self, packet: FramePacket, box: np.ndarray) -> np.ndarray | None:
        started = time.perf_counter()
        set_context = getattr(self.sam, "set_frame_context", None)
        if callable(set_context):
            set_context(packet.step, packet.timestamp_ns)
        mask = self.sam.seed(packet.image_rgb, box)
        self.latency_ms["sam2"] = (time.perf_counter() - started) * 1000.0
        if not getattr(self.sam, "deferred", False) or bool(
            getattr(self.sam, "last_submit_accepted", False)
        ):
            self.last_sam_step = packet.step
        return mask

    def _sam_track(self, packet: FramePacket) -> np.ndarray | None:
        started = time.perf_counter()
        set_context = getattr(self.sam, "set_frame_context", None)
        if callable(set_context):
            set_context(packet.step, packet.timestamp_ns)
        mask = self.sam.track(packet.image_rgb)
        self.latency_ms["sam2"] = (time.perf_counter() - started) * 1000.0
        if not getattr(self.sam, "deferred", False) or bool(
            getattr(self.sam, "last_submit_accepted", False)
        ):
            self.last_sam_step = packet.step
        return mask

    def _validate_precommit_mask(
        self,
        mask: np.ndarray,
        candidate_box: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray | None:
        """Require SAM2 to independently support a detector tracklet."""
        if self._sam_hits_gripper(mask):
            return None
        sam_box = _mask_box(mask)
        if not _valid_xyxy(sam_box, width, height):
            return None
        if self._box_area_fraction(sam_box, width, height) > self.config.maximum_box_area:
            return None
        candidate_dimensions = self._box_dimensions(candidate_box)
        sam_dimensions = self._box_dimensions(sam_box)
        area_ratio = float(np.prod(sam_dimensions) / np.prod(candidate_dimensions))
        candidate_center = (candidate_box[:2] + candidate_box[2:]) * 0.5
        sam_center = (sam_box[:2] + sam_box[2:]) * 0.5
        center_distance = math.hypot(
            float(sam_center[0] - candidate_center[0]) / max(1.0, float(width)),
            float(sam_center[1] - candidate_center[1]) / max(1.0, float(height)),
        )
        if _iou(sam_box, candidate_box) < self.config.precommit_sam_iou:
            return None
        if center_distance > self.config.precommit_sam_center_distance:
            return None
        if not (
            self.config.precommit_sam_min_area_ratio
            <= area_ratio
            <= self.config.precommit_sam_max_area_ratio
        ):
            return None
        return sam_box

    def _clear_precommit(self) -> None:
        self.precommit_track_id = None
        self.precommit_box = None
        self.precommit_timestamp_ns = None

    def _commit_verified_target(
        self,
        *,
        mask: np.ndarray,
        sam_box: np.ndarray,
        source_step: int,
        source_timestamp_ns: int,
        packet: FramePacket,
        source: str,
    ) -> None:
        height, width = packet.image_rgb.shape[:2]
        projected_box = self._project_measurement_to_packet(
            source_step, sam_box, packet
        )
        if not _valid_xyxy(projected_box, width, height):
            self.state = "ACQUIRE_PENDING"
            self._clear_precommit()
            return
        self.target_id += 1
        self._set_authoritative_anchor(
            source_box=sam_box,
            projected_box=projected_box,
            source_step=source_step,
            source_timestamp_ns=source_timestamp_ns,
            current_packet=packet,
            source=source,
        )
        self.mask_contours = self._warp_mask_contours(
            mask, sam_box, projected_box, width, height
        )
        self.state = "COMMITTED"
        self.candidate_tracklets.clear()
        self._clear_precommit()

    def _consume_deferred_sam(self, packet: FramePacket) -> None:
        poll = getattr(self.sam, "poll", None)
        if not callable(poll):
            return
        result = poll()
        if result is None:
            return
        self.latency_ms["sam2"] = float(result.latency_ms)
        if result.error is not None or result.mask is None:
            if self.state == "PRECOMMIT_SAM":
                self.state = "ACQUIRE_PENDING"
                self._clear_precommit()
            return
        if self.state == "PRECOMMIT_SAM":
            candidate_box = self.precommit_box
            if candidate_box is None:
                self.state = "ACQUIRE_PENDING"
                return
            result_height, result_width = result.mask.shape
            sam_box = self._validate_precommit_mask(
                result.mask, candidate_box, result_width, result_height
            )
            if sam_box is None:
                self.state = "ACQUIRE_PENDING"
                self._clear_precommit()
                return
            self._commit_verified_target(
                mask=result.mask,
                sam_box=sam_box,
                source_step=int(result.step),
                source_timestamp_ns=int(result.timestamp_ns),
                packet=packet,
                source="sam2",
            )
            self.sam_corrected_this_frame = self.state == "COMMITTED"
            return
        if self.target_box is None:
            return
        if self._sam_hits_gripper(result.mask):
            self.reset()
            return
        sam_box = _mask_box(result.mask)
        height, width = packet.image_rgb.shape[:2]
        if not _valid_xyxy(sam_box, width, height):
            return
        projected_box = self._project_measurement_to_packet(
            int(result.step), sam_box, packet
        )
        if not _valid_xyxy(projected_box, width, height):
            return
        if not self._projection_is_sane(projected_box, sam_box):
            return
        if (
            self._box_area_fraction(projected_box, width, height)
            > self.config.maximum_box_area
        ):
            return
        self._set_authoritative_anchor(
            source_box=sam_box,
            projected_box=projected_box,
            source_step=int(result.step),
            source_timestamp_ns=int(result.timestamp_ns),
            current_packet=packet,
            source="sam2",
        )
        self.mask_contours = self._warp_mask_contours(
            result.mask, sam_box, projected_box, width, height
        )
        self.sam_corrected_this_frame = True

    def process(self, packet: FramePacket) -> dict[str, Any]:
        started_total = time.perf_counter()
        # Report only modules executed for this frame. Persisted latency values
        # would otherwise make offline p50/p95 counts incorrect.
        self.latency_ms = {}
        self.sam_corrected_this_frame = False
        self.anchor_updated_this_frame = False
        height, width = packet.image_rgb.shape[:2]
        self._remember_frame(packet)
        self._consume_deferred_sam(packet)
        detections: list[Detection] = []
        detector_due = (
            packet.heavy_allowed
            and self.state != "PRECOMMIT_SAM"
            and packet.step - self.last_detector_step >= self.config.detector_interval_frames
        )
        if detector_due:
            detections = self._detect(packet)

        if self.state in {"NO_TARGET", "ACQUIRE_PENDING"}:
            if detector_due:
                candidate = self._update_pending(detections, packet)
                if candidate is not None:
                    candidate_box = candidate.bbox_xyxy.copy()
                    self.precommit_track_id = candidate.track_id
                    self.precommit_box = candidate_box
                    self.precommit_timestamp_ns = packet.timestamp_ns
                    self.state = "PRECOMMIT_SAM"
                    mask = self._sam_seed(packet, candidate_box)
                    sam_box = None if mask is None else _mask_box(mask)
                    if mask is not None:
                        sam_box = self._validate_precommit_mask(
                            mask, candidate_box, width, height
                        )
                        if sam_box is None:
                            self.state = "ACQUIRE_PENDING"
                            self._clear_precommit()
                        else:
                            self._commit_verified_target(
                                mask=mask,
                                sam_box=sam_box,
                                source_step=packet.step,
                                source_timestamp_ns=packet.timestamp_ns,
                                packet=packet,
                                source="sam2",
                            )
        elif self.state == "PRECOMMIT_SAM":
            # Deferred SAM2 owns this state. Until its result is validated the
            # policy intentionally receives target_valid=false.
            if (
                self.precommit_timestamp_ns is not None
                and (packet.timestamp_ns - self.precommit_timestamp_ns) / 1e9
                > self.config.precommit_sam_timeout_s
            ):
                self.state = "ACQUIRE_PENDING"
                self._clear_precommit()
        else:
            flow_started = time.perf_counter()
            flow_box = self.flow.update(packet.image_rgb)
            self.latency_ms["flow"] = (time.perf_counter() - flow_started) * 1000.0
            flow_sane = bool(
                _valid_xyxy(flow_box, width, height)
                and self.flow_reference_box is not None
                and self._projection_is_sane(flow_box, self.flow_reference_box)
                and self._box_area_fraction(flow_box, width, height)
                <= self.config.maximum_box_area
            )
            if flow_sane and not self._box_hits_gripper(
                flow_box, width, height, threshold=self.config.gripper_track_overlap
            ):
                self.target_box = _clip_xyxy(flow_box, width, height)
                self.state = "COMMITTED"
            elif flow_sane:
                self.reset()
            else:
                self.state = "LOST_GRACE"

            sam_due = (
                packet.heavy_allowed
                and self.target_box is not None
                and packet.step - self.last_sam_step >= self.config.sam_interval_frames
            )
            if sam_due:
                mask = self._sam_track(packet)
                sam_box = None if mask is None else _mask_box(mask)
                if mask is not None and self._sam_hits_gripper(mask):
                    self.reset()
                elif (
                    _valid_xyxy(sam_box, width, height)
                    and self._box_area_fraction(sam_box, width, height)
                    <= self.config.maximum_box_area
                ):
                    self._set_authoritative_anchor(
                        source_box=sam_box,
                        projected_box=sam_box,
                        source_step=packet.step,
                        source_timestamp_ns=packet.timestamp_ns,
                        current_packet=packet,
                        source="sam2",
                    )
                    self.mask_contours = _mask_contours(mask)
                elif not getattr(self.sam, "deferred", False):
                    self.state = "LOST_GRACE"

            if self.state == "LOST_GRACE" and detector_due and self.target_box is not None:
                matches = sorted(
                    ((_iou(self.target_box, item.bbox_xyxy), item) for item in detections),
                    key=lambda item: item[0],
                    reverse=True,
                )
                if matches and matches[0][0] >= self.config.reacquire_iou:
                    margin = matches[0][0] - (matches[1][0] if len(matches) > 1 else 0.0)
                    if len(matches) == 1 or margin >= self.config.acquisition_margin:
                        reacquired = matches[0][1].bbox_xyxy.copy()
                        self._set_authoritative_anchor(
                            source_box=reacquired,
                            projected_box=reacquired,
                            source_step=packet.step,
                            source_timestamp_ns=packet.timestamp_ns,
                            current_packet=packet,
                            source="yolo",
                        )
                        mask = self._sam_seed(packet, self.target_box)
                        sam_box = None if mask is None else _mask_box(mask)
                        if mask is not None and self._sam_hits_gripper(mask):
                            self.reset()
                        elif (
                            _valid_xyxy(sam_box, width, height)
                            and self._box_area_fraction(sam_box, width, height)
                            <= self.config.maximum_box_area
                        ):
                            self._set_authoritative_anchor(
                                source_box=sam_box,
                                projected_box=sam_box,
                                source_step=packet.step,
                                source_timestamp_ns=packet.timestamp_ns,
                                current_packet=packet,
                                source="sam2",
                            )
                            self.mask_contours = _mask_contours(mask)

        valid = self.state == "COMMITTED" and self.target_box is not None
        anchor_age_s = None
        if self.sam_anchor_timestamp_ns is not None:
            anchor_age_s = max(
                0.0, (packet.timestamp_ns - self.sam_anchor_timestamp_ns) / 1e9
            )
            if anchor_age_s > self.config.sam_anchor_max_age_s:
                self.reset()
                valid = False
        if valid and self.target_box is not None:
            self._update_velocity(self.target_box, packet.timestamp_ns, width, height)
            bbox = _xyxy_to_cxcywh_normalized(self.target_box, width, height)
            self.box_history[packet.step] = self.target_box.copy()
            while len(self.box_history) > 96:
                self.box_history.popitem(last=False)
        else:
            bbox = np.zeros(4, dtype=np.float32)
            self.velocity.fill(0)
        self.latency_ms["producer_total"] = (time.perf_counter() - started_total) * 1000.0
        source = "none"
        if valid:
            source = (
                "sam2_async"
                if self.sam_corrected_this_frame
                else self.anchor_source
                if self.anchor_updated_this_frame
                else "optical_flow"
            )
        anchor_bbox = (
            np.zeros(4, dtype=np.float32)
            if self.sam_anchor_box is None
            else _xyxy_to_cxcywh_normalized(self.sam_anchor_box, width, height)
        )
        projection_area_ratio = None
        if self.target_box is not None and self.flow_reference_box is not None:
            current_dimensions = self._box_dimensions(self.target_box)
            reference_dimensions = self._box_dimensions(self.flow_reference_box)
            projection_area_ratio = float(
                np.prod(current_dimensions / reference_dimensions)
            )
        return {
            "schema_version": 1,
            "camera_timestamp_ns": int(packet.timestamp_ns),
            "target_valid": bool(valid),
            "target_instance_id": int(self.target_id) if valid else -1,
            "bbox_cxcywh": bbox.astype(float).tolist(),
            "velocity_cxcywh_per_s": self.velocity.astype(float).tolist(),
            "source": source,
            "tracker_state": self.state,
            "anchor_source": self.anchor_source,
            "anchor_frame_step": self.sam_anchor_step,
            "anchor_age_s": anchor_age_s,
            "anchor_bbox_cxcywh": anchor_bbox.astype(float).tolist(),
            "projection_area_ratio": projection_area_ratio,
            "detector_candidates": self.latest_candidates,
            "sam2_mask_contours": self.mask_contours if valid else [],
            "gripper_mask_contours": (
                [
                    [[float(x), float(y)] for x, y in polygon]
                    for polygon in self.config.gripper_mask_polygons
                ]
                if self.config.gripper_self_mask_enabled
                else []
            ),
            "latency_ms": {key: float(value) for key, value in self.latency_ms.items()},
            "frame_step": int(packet.step),
            "heavy_allowed": bool(packet.heavy_allowed),
        }


class AsyncOnlineTargetProducer:
    """Non-blocking frame consumer and atomic snapshot publisher."""

    def __init__(
        self,
        config: OnlineTrackerConfig,
        *,
        detector: DetectorBackend | None = None,
        sam: SamBackend | None = None,
    ) -> None:
        self.config = config
        self.queue: queue.Queue[FramePacket | None] = queue.Queue(
            maxsize=max(1, config.queue_size)
        )
        # Model construction is synchronous and happens before the rate loop.
        self.detector = detector or YoloWorldApricotDetector(config)
        self.sam = sam or AsyncSam2Tiny(StreamingSam2Tiny(config))
        self.tracker = CausalApricotTracker(config, self.detector, self.sam)
        self.thread: threading.Thread | None = None
        self.frames_submitted = 0
        self.frames_processed = 0
        self.frames_dropped = 0
        self.publish_errors = 0
        self.worker_error: str | None = None
        self._reset_requested = threading.Event()
        self._policy_query_active = threading.Event()
        self._timing_lock = threading.Lock()
        self._last_policy_query_end_s: float | None = None
        self._gripper_open = False
        self._target_inhibited = False
        self._previous_gripper: float | None = None
        self._statistics: dict[str, deque[float]] = {
            key: deque(maxlen=2048)
            for key in ("detector", "sam2", "flow", "producer_total")
        }

    def start(self) -> None:
        if self.thread is not None:
            return
        self.config.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        for backend in (self.detector, self.sam):
            warmup = getattr(backend, "warmup", None)
            if callable(warmup):
                warmup()
        sam_start = getattr(self.sam, "start", None)
        if callable(sam_start):
            sam_start()
        self._publish(self._no_target_payload("startup"))
        self.thread = threading.Thread(
            target=self._worker,
            name="online-apricot-target-producer",
            daemon=True,
        )
        self.thread.start()

    def close(self) -> None:
        if self.thread is None:
            return
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            self.queue.put_nowait(None)
        self.thread.join(timeout=10.0)
        if self.thread.is_alive():
            self.worker_error = "tracker worker did not stop within 10 seconds"
        self.thread = None
        sam_close = getattr(self.sam, "close", None)
        if callable(sam_close):
            sam_close()
        self._publish(self._no_target_payload("shutdown"))

    def notify_gripper(self, value: float) -> None:
        value = float(value)
        if value >= self.config.gripper_open_threshold:
            self._gripper_open = True
            self._target_inhibited = False
        closing_edge = (
            self._gripper_open
            and value <= self.config.gripper_close_threshold
            and (
                self._previous_gripper is None
                or self._previous_gripper > self.config.gripper_close_threshold
            )
        )
        self._previous_gripper = value
        if closing_edge:
            self._gripper_open = False
            self._target_inhibited = True
            self.request_reset("gripper_close")

    def notify_policy_query_start(self) -> None:
        self._policy_query_active.set()

    def notify_policy_query_end(self) -> None:
        with self._timing_lock:
            self._last_policy_query_end_s = time.monotonic()
        self._policy_query_active.clear()

    def _heavy_window_open(self) -> bool:
        if self._policy_query_active.is_set():
            return False
        with self._timing_lock:
            last_end = self._last_policy_query_end_s
        # Standalone replay has no policy notification and uses frame phases.
        if last_end is None:
            return True
        return time.monotonic() - last_end <= 0.12

    def request_reset(self, reason: str) -> None:
        self._reset_requested.set()
        self._publish(self._no_target_payload(reason))

    def submit(self, step: int, image_rgb: np.ndarray, timestamp_ns: int | None = None) -> bool:
        if self._target_inhibited:
            return False
        phase = int(step) % max(1, self.config.query_frequency)
        heavy_allowed = phase in set(self.config.gpu_slot_phases)
        packet = FramePacket(
            step=int(step),
            timestamp_ns=time.time_ns() if timestamp_ns is None else int(timestamp_ns),
            image_rgb=np.ascontiguousarray(image_rgb).copy(),
            heavy_allowed=heavy_allowed,
        )
        try:
            self.queue.put_nowait(packet)
            self.frames_submitted += 1
            return True
        except queue.Full:
            try:
                _ = self.queue.get_nowait()
                self.frames_dropped += 1
                self.queue.put_nowait(packet)
                self.frames_submitted += 1
                return True
            except queue.Empty:
                self.frames_dropped += 1
                return False

    def _worker(self) -> None:
        while True:
            packet = self.queue.get()
            if packet is None:
                self.queue.task_done()
                break
            try:
                if self._reset_requested.is_set():
                    self.tracker.reset()
                    self._reset_requested.clear()
                effective_packet = FramePacket(
                    step=packet.step,
                    timestamp_ns=packet.timestamp_ns,
                    image_rgb=packet.image_rgb,
                    heavy_allowed=bool(
                        packet.heavy_allowed and self._heavy_window_open()
                    ),
                )
                payload = self.tracker.process(effective_packet)
                self._publish(payload)
                for key, value in payload.get("latency_ms", {}).items():
                    if key in self._statistics:
                        self._statistics[key].append(float(value))
                self.frames_processed += 1
            except Exception as exc:  # fail closed; the policy sees no target
                self.worker_error = f"{type(exc).__name__}: {exc}"
                self.tracker.reset()
                self._publish(self._no_target_payload("worker_error"))
            finally:
                self.queue.task_done()

    def _no_target_payload(self, reason: str) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "camera_timestamp_ns": time.time_ns(),
            "target_valid": False,
            "target_instance_id": -1,
            "bbox_cxcywh": [0.0, 0.0, 0.0, 0.0],
            "velocity_cxcywh_per_s": [0.0, 0.0, 0.0, 0.0],
            "source": "none",
            "tracker_state": "NO_TARGET",
            "detector_candidates": [],
            "sam2_mask_contours": [],
            "gripper_mask_contours": (
                [
                    [[float(x), float(y)] for x, y in polygon]
                    for polygon in self.config.gripper_mask_polygons
                ]
                if self.config.gripper_self_mask_enabled
                else []
            ),
            "latency_ms": {},
            "reason": reason,
        }

    def _publish(self, payload: dict[str, Any]) -> None:
        try:
            path = self.config.snapshot_path
            temporary = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.partial"
            )
            temporary.write_text(
                json.dumps(payload, separators=(",", ":")), encoding="utf-8"
            )
            temporary.replace(path)
        except OSError:
            self.publish_errors += 1

    @staticmethod
    def _percentiles(values: deque[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
        array = np.asarray(values, dtype=np.float64)
        return {
            "count": int(len(array)),
            "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)),
            "max_ms": float(array.max()),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "config": {
                **asdict(self.config),
                "snapshot_path": str(self.config.snapshot_path),
                "yolo_model": str(self.config.yolo_model),
                "sam2_checkpoint": str(self.config.sam2_checkpoint),
            },
            "frames_submitted": int(self.frames_submitted),
            "frames_processed": int(self.frames_processed),
            "frames_dropped": int(self.frames_dropped),
            "publish_errors": int(self.publish_errors),
            "worker_error": self.worker_error,
            "sam_worker": (
                self.sam.summary() if hasattr(self.sam, "summary") else None
            ),
            "latency": {
                key: self._percentiles(values)
                for key, values in self._statistics.items()
            },
        }


def _atomic_publish(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def _process_target_worker(
    config: OnlineTrackerConfig,
    frame_queue,
    reset_event,
    ready_event,
    cpu_affinity: tuple[int, ...],
    summary_path: str,
) -> None:
    """Child entry point: no policy imports and no policy CUDA context."""
    if cpu_affinity and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpu_affinity))
    try:
        os.nice(10)
    except OSError:
        pass
    import torch

    # This setting is isolated to the child. Ultralytics may change it again,
    # but it can no longer affect HPT preprocessing in the parent process.
    # Preserve host CPU headroom for camera I/O and HPT preprocessing.
    torch.set_num_threads(min(2, max(1, os.cpu_count() or 1)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(1)
    detector = YoloWorldApricotDetector(config)
    sam = AsyncSam2Tiny(StreamingSam2Tiny(config))
    detector.warmup()
    sam.warmup()
    sam.start()
    # The robot loop starts only after all imports, model loads, and warm-ups
    # have completed, avoiding a transient query-latency spike at rollout start.
    ready_event.set()
    tracker = CausalApricotTracker(config, detector, sam)
    latency: dict[str, deque[float]] = {
        key: deque(maxlen=4096)
        for key in ("detector", "sam2", "flow", "producer_total")
    }
    processed = 0
    worker_error = None
    try:
        while True:
            packet = frame_queue.get()
            if packet is None:
                break
            if reset_event.is_set():
                tracker.reset()
                reset_event.clear()
            try:
                payload = tracker.process(packet)
                _atomic_publish(config.snapshot_path, payload)
                for key, value in payload.get("latency_ms", {}).items():
                    if key in latency:
                        latency[key].append(float(value))
                processed += 1
            except Exception as exc:
                worker_error = f"{type(exc).__name__}: {exc}"
                tracker.reset()
                _atomic_publish(
                    config.snapshot_path,
                    {
                        "schema_version": 1,
                        "camera_timestamp_ns": time.time_ns(),
                        "target_valid": False,
                        "target_instance_id": -1,
                        "bbox_cxcywh": [0.0, 0.0, 0.0, 0.0],
                        "velocity_cxcywh_per_s": [0.0, 0.0, 0.0, 0.0],
                        "source": "none",
                        "tracker_state": "NO_TARGET",
                        "reason": "worker_error",
                        "worker_error": worker_error,
                    },
                )
    finally:
        sam.close()
        summary = {
            "frames_processed": processed,
            "worker_error": worker_error,
            "sam_worker": sam.summary(),
            "latency": {
                key: AsyncOnlineTargetProducer._percentiles(values)
                for key, values in latency.items()
            },
        }
        Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")


class ProcessOnlineTargetProducer:
    """Process-isolated producer so detector/SAM CPU pools cannot slow HPT."""

    def __init__(self, config: OnlineTrackerConfig) -> None:
        self.config = config
        self.context = mp.get_context("spawn")
        self.queue = self.context.Queue(maxsize=max(1, config.queue_size))
        self.reset_event = self.context.Event()
        self.ready_event = self.context.Event()
        self.process = None
        self.frames_submitted = 0
        self.frames_dropped = 0
        self._gripper_open = False
        self._target_inhibited = False
        self._previous_gripper: float | None = None
        self.summary_path = config.snapshot_path.with_suffix(".producer_summary.json")
        self._parent_affinity: set[int] | None = None

    @staticmethod
    def _split_cpu_affinity() -> tuple[set[int], tuple[int, ...]]:
        """Reserve complete physical cores for the CPU sidecar.

        Keeping both SMT siblings together prevents SAM2/YOLO from stealing
        the cores used by camera decoding and HPT host-side preprocessing.
        """
        if not hasattr(os, "sched_getaffinity"):
            return set(), ()
        available = set(os.sched_getaffinity(0))
        groups: dict[tuple[str, str], set[int]] = {}
        for cpu in sorted(available):
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            try:
                package = (topology / "physical_package_id").read_text().strip()
                core = (topology / "core_id").read_text().strip()
            except OSError:
                package, core = "0", str(cpu)
            groups.setdefault((package, core), set()).add(cpu)
        ordered = sorted(groups.values(), key=lambda item: max(item))
        if len(ordered) < 8:
            return available, ()
        # Four dedicated cores are the default on the 16-core 5080 Laptop
        # host. This leaves twelve physical cores for HPT/cameras while giving
        # the low-rate detector and SAM correction enough throughput.
        reserve_count = min(4, len(ordered) // 2)
        sidecar = set().union(*ordered[-reserve_count:])
        parent = available - sidecar
        return parent, tuple(sorted(sidecar))

    def start(self) -> None:
        if self.process is not None:
            return
        self.config.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_publish(
            self.config.snapshot_path,
            {
                "schema_version": 1,
                "camera_timestamp_ns": time.time_ns(),
                "target_valid": False,
                "target_instance_id": -1,
                "bbox_cxcywh": [0.0, 0.0, 0.0, 0.0],
                "velocity_cxcywh_per_s": [0.0, 0.0, 0.0, 0.0],
                "source": "none",
                "tracker_state": "NO_TARGET",
                "reason": "producer_starting",
            },
        )
        parent_affinity, sidecar_affinity = self._split_cpu_affinity()
        if parent_affinity and sidecar_affinity:
            self._parent_affinity = set(os.sched_getaffinity(0))
        self.process = self.context.Process(
            target=_process_target_worker,
            args=(
                self.config,
                self.queue,
                self.reset_event,
                self.ready_event,
                sidecar_affinity,
                str(self.summary_path),
            ),
            name="apricot-target-producer",
            daemon=True,
        )
        self.process.start()
        if self._parent_affinity is not None:
            os.sched_setaffinity(0, parent_affinity)
        deadline = time.monotonic() + 120.0
        while not self.ready_event.wait(timeout=0.2):
            if not self.process.is_alive():
                if self._parent_affinity is not None:
                    os.sched_setaffinity(0, self._parent_affinity)
                raise RuntimeError(
                    "Apricot target producer exited while loading YOLO/SAM2; "
                    f"exit code={self.process.exitcode}"
                )
            if time.monotonic() >= deadline:
                self.process.terminate()
                self.process.join(timeout=5.0)
                if self._parent_affinity is not None:
                    os.sched_setaffinity(0, self._parent_affinity)
                raise TimeoutError("Apricot target producer warm-up exceeded 120 s")

    def close(self) -> None:
        if self.process is None:
            return
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            try:
                _ = self.queue.get_nowait()
            except queue.Empty:
                pass
            self.queue.put_nowait(None)
        self.process.join(timeout=15.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5.0)
        self.queue.close()
        self.process = None
        if self._parent_affinity is not None:
            os.sched_setaffinity(0, self._parent_affinity)
            self._parent_affinity = None
        _atomic_publish(
            self.config.snapshot_path,
            {
                "schema_version": 1,
                "camera_timestamp_ns": time.time_ns(),
                "target_valid": False,
                "target_instance_id": -1,
                "bbox_cxcywh": [0.0, 0.0, 0.0, 0.0],
                "velocity_cxcywh_per_s": [0.0, 0.0, 0.0, 0.0],
                "source": "none",
                "tracker_state": "NO_TARGET",
                "reason": "producer_shutdown",
            },
        )

    def submit(self, step: int, image_rgb: np.ndarray, timestamp_ns: int | None = None) -> bool:
        if self._target_inhibited:
            return False
        packet = FramePacket(
            step=int(step),
            timestamp_ns=time.time_ns() if timestamp_ns is None else int(timestamp_ns),
            image_rgb=np.ascontiguousarray(image_rgb).copy(),
            # CPU backends do not contend with HPT CUDA. The frame phase still
            # limits detector/SAM request frequency inside the state machine.
            heavy_allowed=(
                int(step) % max(1, self.config.query_frequency)
                in set(self.config.gpu_slot_phases)
            ),
        )
        try:
            self.queue.put_nowait(packet)
            self.frames_submitted += 1
            return True
        except queue.Full:
            try:
                _ = self.queue.get_nowait()
                self.frames_dropped += 1
                self.queue.put_nowait(packet)
                self.frames_submitted += 1
                return True
            except queue.Empty:
                self.frames_dropped += 1
                return False

    def notify_gripper(self, value: float) -> None:
        value = float(value)
        if value >= self.config.gripper_open_threshold:
            self._gripper_open = True
            self._target_inhibited = False
        closing_edge = (
            self._gripper_open
            and value <= self.config.gripper_close_threshold
            and (
                self._previous_gripper is None
                or self._previous_gripper > self.config.gripper_close_threshold
            )
        )
        self._previous_gripper = value
        if closing_edge:
            self._gripper_open = False
            self._target_inhibited = True
            self.request_reset("gripper_close")

    def request_reset(self, reason: str) -> None:
        self.reset_event.set()
        _atomic_publish(
            self.config.snapshot_path,
            {
                "schema_version": 1,
                "camera_timestamp_ns": time.time_ns(),
                "target_valid": False,
                "target_instance_id": -1,
                "bbox_cxcywh": [0.0, 0.0, 0.0, 0.0],
                "velocity_cxcywh_per_s": [0.0, 0.0, 0.0, 0.0],
                "source": "none",
                "tracker_state": "NO_TARGET",
                "gripper_mask_contours": (
                    [
                        [[float(x), float(y)] for x, y in polygon]
                        for polygon in self.config.gripper_mask_polygons
                    ]
                    if self.config.gripper_self_mask_enabled
                    else []
                ),
                "reason": reason,
            },
        )

    def notify_policy_query_start(self) -> None:
        pass

    def notify_policy_query_end(self) -> None:
        pass

    def summary(self) -> dict[str, Any]:
        child = None
        if self.summary_path.is_file():
            try:
                child = json.loads(self.summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                child = None
        return {
            "process_isolated": True,
            "frames_submitted": self.frames_submitted,
            "frames_dropped": self.frames_dropped,
            "child": child,
            "summary_path": str(self.summary_path),
        }
