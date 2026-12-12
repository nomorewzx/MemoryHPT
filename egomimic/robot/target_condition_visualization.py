"""Visualization helpers for the live optional-target tracker contract.

The policy must always receive the untouched wrist image.  These helpers draw
on a copy for operator monitoring and recorded diagnostics only.
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_atomic_json(
    path: str | Path | None,
    *,
    previous_mtime_ns: int | None = None,
    previous_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Read an atomically-renamed tracker snapshot, reusing cached content."""
    if path is None:
        return previous_payload, previous_mtime_ns
    snapshot_path = Path(path).expanduser()
    if not snapshot_path.is_file():
        return previous_payload, previous_mtime_ns
    stat = snapshot_path.stat()
    if stat.st_mtime_ns == previous_mtime_ns:
        return previous_payload, previous_mtime_ns
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Tracker snapshot must be a JSON object")
    return payload, stat.st_mtime_ns


def _bbox_cxcywh(item: dict[str, Any]) -> np.ndarray | None:
    value = item.get("bbox_cxcywh", item.get("bbox"))
    if value is None:
        xyxy = item.get("bbox_xyxy")
        if xyxy is None:
            return None
        x1, y1, x2, y2 = np.asarray(xyxy, dtype=np.float32)
        value = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    bbox = np.asarray(value, dtype=np.float32)
    if bbox.shape != (4,) or not np.all(np.isfinite(bbox)):
        return None
    return bbox


def _pixel_box(bbox: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    cx, cy, box_width, box_height = [float(value) for value in bbox]
    x1 = int(round((cx - box_width / 2.0) * width))
    y1 = int(round((cy - box_height / 2.0) * height))
    x2 = int(round((cx + box_width / 2.0) * width))
    y2 = int(round((cy + box_height / 2.0) * height))
    return (
        int(np.clip(x1, 0, max(0, width - 1))),
        int(np.clip(y1, 0, max(0, height - 1))),
        int(np.clip(x2, 0, max(0, width - 1))),
        int(np.clip(y2, 0, max(0, height - 1))),
    )


def _draw_label(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    x, y = origin
    y = max(16, y)
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_target_tracker_overlay(
    image_rgb: np.ndarray,
    payload: dict[str, Any] | None,
    *,
    now_s: float,
) -> np.ndarray:
    """Render detector candidates, SAM2 mask/box and tracker state on RGB."""
    image = np.asarray(image_rgb).copy()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image HxWx3, got {image.shape}")
    height, width = image.shape[:2]
    if payload is None:
        _draw_label(image, "TARGET: no snapshot", (8, 20), (255, 80, 80))
        return image

    candidates = payload.get("detector_candidates", payload.get("detections", []))
    if not isinstance(candidates, list):
        candidates = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        bbox = _bbox_cxcywh(candidate)
        if bbox is None:
            continue
        x1, y1, x2, y2 = _pixel_box(bbox, width, height)
        selected = bool(candidate.get("selected", False))
        color = (255, 150, 0) if selected else (255, 220, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        score = candidate.get("score")
        candidate_id = candidate.get("candidate_id", candidate.get("track_id", index))
        label = f"det {candidate_id}"
        if score is not None:
            label += f" {float(score):.2f}"
        if candidate.get("hits") is not None:
            label += f" h{int(candidate['hits'])}"
        _draw_label(image, label, (x1, y1 - 3), color)

    contours = payload.get("sam2_mask_contours", payload.get("mask_contours", []))
    if isinstance(contours, list):
        mask_layer = image.copy()
        drew_mask = False
        for contour in contours:
            points = np.asarray(contour, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                continue
            if np.nanmax(np.abs(points)) <= 1.5:
                points = points * np.asarray([width, height], dtype=np.float32)
            cv2.fillPoly(mask_layer, [np.round(points).astype(np.int32)], (0, 255, 80))
            drew_mask = True
        if drew_mask:
            image = cv2.addWeighted(image, 0.72, mask_layer, 0.28, 0.0)

    gripper_contours = payload.get("gripper_mask_contours", [])
    if isinstance(gripper_contours, list):
        self_layer = image.copy()
        drew_self_mask = False
        for contour in gripper_contours:
            points = np.asarray(contour, dtype=np.float32)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                continue
            if np.nanmax(np.abs(points)) <= 1.5:
                points = points * np.asarray([width, height], dtype=np.float32)
            cv2.fillPoly(
                self_layer, [np.round(points).astype(np.int32)], (255, 40, 40)
            )
            cv2.polylines(
                image,
                [np.round(points).astype(np.int32)],
                True,
                (255, 80, 80),
                1,
                cv2.LINE_AA,
            )
            drew_self_mask = True
        if drew_self_mask:
            image = cv2.addWeighted(image, 0.90, self_layer, 0.10, 0.0)

    target_item = {
        "bbox_cxcywh": payload.get("bbox_cxcywh", payload.get("bbox"))
    }
    target_bbox = _bbox_cxcywh(target_item)
    valid = bool(payload.get("target_valid", payload.get("valid", False)))
    policy_debug = payload.get("policy_condition_debug", {})
    if not isinstance(policy_debug, dict):
        policy_debug = {}
    policy_valid = bool(policy_debug.get("valid", valid))
    policy_reason = str(policy_debug.get("reason", "producer_only"))
    source = str(payload.get("source", "none"))
    state = str(payload.get("tracker_state", "UNKNOWN"))
    track_id = payload.get("target_instance_id", payload.get("track_id"))
    timestamp_s = payload.get("capture_timestamp_s")
    if timestamp_s is None and payload.get("camera_timestamp_ns") is not None:
        timestamp_s = float(payload["camera_timestamp_ns"]) / 1e9
    age_s = max(0.0, now_s - float(timestamp_s)) if timestamp_s is not None else float("nan")

    if target_bbox is not None:
        x1, y1, x2, y2 = _pixel_box(target_bbox, width, height)
        color = (0, 255, 80) if valid and policy_valid else (255, 70, 70)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        _draw_label(image, f"target {track_id} {source}", (x1, y1 - 5), color)

    age_text = "n/a" if not np.isfinite(age_s) else f"{age_s * 1000.0:.0f}ms"
    status_color = (0, 255, 80) if valid else (255, 80, 80)
    _draw_label(
        image,
        f"{state} valid={int(valid)} source={source} age={age_text}",
        (8, 20),
        status_color,
    )
    _draw_label(
        image,
        f"HPT target_valid={int(policy_valid)} reason={policy_reason}",
        (8, 40),
        (0, 255, 80) if policy_valid else (255, 80, 80),
    )
    latency = payload.get("latency_ms")
    if isinstance(latency, dict):
        parts = [f"{key}={float(value):.1f}" for key, value in sorted(latency.items())]
        _draw_label(image, "latency " + " ".join(parts), (8, 60), (180, 220, 255))
    return image


class AsyncTargetOverlayRecorder:
    """Draw and encode tracker overlays entirely off the control-loop thread."""

    def __init__(
        self,
        video_path: str | Path | None,
        metadata_path: str | Path | None,
        *,
        fps: float,
        codec: str,
        queue_size: int,
        every_n_steps: int,
        show_window: bool,
        window_name: str,
    ) -> None:
        self.video_path = Path(video_path).expanduser() if video_path else None
        self.metadata_path = Path(metadata_path).expanduser() if metadata_path else None
        self.fps = float(fps)
        self.codec = str(codec)
        self.every_n_steps = max(1, int(every_n_steps))
        self.show_window = bool(show_window)
        self.window_name = str(window_name)
        self.enabled = bool(self.video_path or self.metadata_path or self.show_window)
        self.queue: queue.Queue[tuple[int, np.ndarray, dict[str, Any] | None, float] | None]
        self.queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self.thread: threading.Thread | None = None
        self.writer = None
        self.metadata_handle = None
        self.frames_enqueued = 0
        self.frames_written = 0
        self.frames_dropped = 0
        self.error: str | None = None

    def __enter__(self):
        if not self.enabled:
            return self
        if self.fps <= 0:
            raise ValueError("Overlay video fps must be positive")
        if self.video_path is not None:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
        if self.metadata_path is not None:
            self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.thread = threading.Thread(
            target=self._worker,
            name="async-target-overlay-recorder",
            daemon=True,
        )
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def enqueue(
        self,
        step: int,
        image_rgb: np.ndarray,
        payload: dict[str, Any] | None,
        *,
        now_s: float,
    ) -> bool:
        if not self.enabled or step % self.every_n_steps != 0:
            return False
        item = (
            int(step),
            np.ascontiguousarray(image_rgb).copy(),
            None if payload is None else dict(payload),
            float(now_s),
        )
        try:
            self.queue.put_nowait(item)
            self.frames_enqueued += 1
            return True
        except queue.Full:
            self.frames_dropped += 1
            return False

    def close(self) -> None:
        if self.thread is None:
            return
        try:
            self.queue.put(None, timeout=1.0)
        except queue.Full:
            self.frames_dropped += 1
            try:
                _ = self.queue.get_nowait()
                self.queue.put_nowait(None)
            except queue.Empty:
                pass
        self.thread.join(timeout=10.0)
        if self.thread.is_alive():
            self.error = "overlay worker did not stop within 10 seconds"
        self.thread = None

    def _worker(self) -> None:
        try:
            if self.metadata_path is not None:
                self.metadata_handle = self.metadata_path.open("a", encoding="utf-8")
            while True:
                item = self.queue.get()
                if item is None:
                    self.queue.task_done()
                    break
                step, image_rgb, payload, now_s = item
                try:
                    if self.metadata_handle is not None:
                        self.metadata_handle.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "render_timestamp_s": now_s,
                                    "snapshot": payload,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        self.metadata_handle.flush()
                    if self.video_path is not None or self.show_window:
                        visual = draw_target_tracker_overlay(
                            image_rgb, payload, now_s=now_s
                        )
                        frame_bgr = cv2.cvtColor(visual, cv2.COLOR_RGB2BGR)
                        if self.video_path is not None:
                            if self.writer is None:
                                height, width = frame_bgr.shape[:2]
                                fourcc = cv2.VideoWriter_fourcc(*self.codec)
                                self.writer = cv2.VideoWriter(
                                    str(self.video_path),
                                    fourcc,
                                    self.fps,
                                    (width, height),
                                )
                                if not self.writer.isOpened():
                                    raise RuntimeError(
                                        f"Failed to open overlay writer: {self.video_path}"
                                    )
                            self.writer.write(frame_bgr)
                            self.frames_written += 1
                        if self.show_window:
                            cv2.imshow(self.window_name, frame_bgr)
                            cv2.waitKey(1)
                except Exception as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
                    self.frames_dropped += 1
                finally:
                    self.queue.task_done()
        finally:
            if self.metadata_handle is not None:
                self.metadata_handle.close()
                self.metadata_handle = None
            if self.writer is not None:
                self.writer.release()
                self.writer = None
            if self.show_window:
                try:
                    cv2.destroyWindow(self.window_name)
                except cv2.error:
                    pass

    def summary(self) -> dict[str, Any]:
        return {
            "video_path": None if self.video_path is None else str(self.video_path),
            "metadata_path": (
                None if self.metadata_path is None else str(self.metadata_path)
            ),
            "frames_enqueued": int(self.frames_enqueued),
            "frames_written": int(self.frames_written),
            "frames_dropped": int(self.frames_dropped),
            "error": self.error,
            "cpu_async": True,
        }
