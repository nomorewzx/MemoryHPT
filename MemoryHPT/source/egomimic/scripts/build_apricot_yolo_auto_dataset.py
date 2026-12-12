"""Build a single-class Apricot YOLO dataset without manual review.

The builder combines three existing sources of supervision:

* sparse YOLO-World apple/orange proposals;
* temporal agreement between neighboring sparse frames;
* accepted SAM2 target tracks as high-confidence anchors.

Raw apple/orange boxes are merged class-agnostically before they can become
labels.  The calibrated Pingti wrist gripper self-mask removes robot false
positives.  Complete source episodes are assigned to one split to prevent
adjacent-frame leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from egomimic.robot.online_apricot_target_tracker import (
    PINGTI_WRIST_GRIPPER_POLYGONS,
    _box_mask_overlap,
    _normalized_polygon_mask,
)


@dataclass
class Candidate:
    box: np.ndarray  # normalized xyxy
    score: float
    anchor: bool = False
    temporal: bool = False


@dataclass
class FrameRecord:
    dataset: str
    episode: int
    frame: int
    image: Path
    job_status: str
    raw_count: int
    boxes: list[Candidate]


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(first[2] - first[0])) * max(
        0.0, float(first[3] - first[1])
    )
    area_b = max(0.0, float(second[2] - second[0])) * max(
        0.0, float(second[3] - second[1])
    )
    union = area_a + area_b - intersection
    return 0.0 if union <= 0 else intersection / union


def _center_size(box: np.ndarray) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def _related(first: np.ndarray, second: np.ndarray) -> bool:
    if _iou(first, second) >= 0.25:
        return True
    ax, ay, aw, ah = _center_size(first)
    bx, by, bw, bh = _center_size(second)
    size_ratio = max(aw * ah, bw * bh) / max(1e-6, min(aw * ah, bw * bh))
    return math.hypot(ax - bx, ay - by) <= 0.075 and size_ratio <= 2.5


def _merge_class_agnostic(
    candidates: list[Candidate], threshold: float
) -> list[Candidate]:
    """Weighted-box fusion for connected, class-agnostic IoU groups."""
    pending = sorted(candidates, key=lambda item: (item.anchor, item.score), reverse=True)
    result: list[Candidate] = []
    while pending:
        seed = pending.pop(0)
        group = [seed]
        changed = True
        while changed:
            changed = False
            keep: list[Candidate] = []
            for item in pending:
                if any(_iou(item.box, member.box) >= threshold for member in group):
                    group.append(item)
                    changed = True
                else:
                    keep.append(item)
            pending = keep
        anchors = [item for item in group if item.anchor]
        if anchors:
            # Human-accepted SAM2 tracks are the geometric authority.
            box = anchors[0].box.copy()
            score = 1.0
        else:
            weights = np.asarray([max(0.05, item.score) for item in group])
            box = np.average(
                np.stack([item.box for item in group]), axis=0, weights=weights
            ).astype(np.float32)
            score = max(item.score for item in group)
        result.append(
            Candidate(
                box=box,
                score=float(score),
                anchor=bool(anchors),
                temporal=any(item.temporal for item in group),
            )
        )
    return sorted(result, key=lambda item: (item.anchor, item.score), reverse=True)


def _episode_split(dataset: str, episode: int) -> str:
    digest = hashlib.sha256(f"{dataset}:{episode}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _even_diverse_sample(records: list[FrameRecord], maximum: int) -> list[FrameRecord]:
    if len(records) <= maximum:
        return records
    records = sorted(records, key=lambda item: item.frame)
    boundaries = np.linspace(0, len(records), maximum + 1).astype(int)
    selected: list[FrameRecord] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        chunk = records[start:max(start + 1, end)]

        def priority(item: FrameRecord) -> tuple[float, ...]:
            anchors = sum(box.anchor for box in item.boxes)
            cx_distance = min(
                (
                    math.hypot(_center_size(box.box)[0] - 0.5, _center_size(box.box)[1] - 0.72)
                    for box in item.boxes
                ),
                default=2.0,
            )
            return (float(len(item.boxes) >= 2), anchors, -cx_distance, item.raw_count)

        selected.append(max(chunk, key=priority))
    return selected


def _safe_link(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def build(args: argparse.Namespace) -> dict[str, Any]:
    workspace = args.workspace.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    partial = output.with_name(f".{output.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    for split in ("train", "val", "test"):
        (partial / "images" / split).mkdir(parents=True, exist_ok=True)
        (partial / "labels" / split).mkdir(parents=True, exist_ok=True)

    detector_root = workspace / "cache" / "apricot_prelabels"
    inputs = json.loads((detector_root / "detector-input.json").read_text())["images"]
    outputs = json.loads((detector_root / "detector-output.json").read_text())["images"]
    input_paths = {str(item["key"]): Path(item["path"]) for item in inputs}

    connection = sqlite3.connect(workspace / "annotations.sqlite3")
    connection.row_factory = sqlite3.Row
    job_rows = connection.execute(
        """
        SELECT j.id, j.status, d.name AS dataset_name, e.episode_index
        FROM jobs j
        JOIN episodes e ON e.id=j.episode_id
        JOIN datasets d ON d.id=e.dataset_id
        """
    ).fetchall()
    jobs = {str(row["id"]): dict(row) for row in job_rows}
    connection.close()

    sidecar_root = workspace / "exports" / args.target_export / "episodes"
    sidecars: dict[tuple[str, int], dict[str, np.ndarray]] = {}

    def target_arrays(dataset: str, episode: int) -> dict[str, np.ndarray] | None:
        key = (dataset, episode)
        if key in sidecars:
            return sidecars[key]
        path = sidecar_root / f"{dataset}-episode-{episode:06d}.npz"
        if not path.is_file():
            return None
        with np.load(path) as values:
            arrays = {
                "bbox": values["target_bbox_wrist"].copy(),
                "visible": values["target_visible"].copy(),
            }
        sidecars[key] = arrays
        return arrays

    gripper_mask = _normalized_polygon_mask(
        480, 640, PINGTI_WRIST_GRIPPER_POLYGONS
    )
    records_by_episode: dict[tuple[str, int], dict[int, FrameRecord]] = defaultdict(dict)
    filtered_gripper = 0
    raw_boxes = 0
    fused_boxes = 0
    target_anchors = 0

    for key, raw_candidates in outputs.items():
        job_id, frame_text = key.rsplit(":", 1)
        job = jobs.get(job_id)
        image = input_paths.get(key)
        if job is None or image is None or not image.is_file():
            continue
        frame = int(frame_text)
        episode_key = (str(job["dataset_name"]), int(job["episode_index"]))
        candidates: list[Candidate] = []
        raw_boxes += len(raw_candidates)
        for item in raw_candidates:
            score = float(item.get("score", 0.0))
            if score < args.raw_confidence:
                continue
            box = np.clip(np.asarray(item["bbox"], dtype=np.float32), 0.0, 1.0)
            if box.shape != (4,) or box[2] <= box[0] or box[3] <= box[1]:
                continue
            area = float((box[2] - box[0]) * (box[3] - box[1]))
            pixel_box = box * np.asarray([640, 480, 640, 480], dtype=np.float32)
            if area > args.maximum_box_area:
                continue
            if _box_mask_overlap(pixel_box, gripper_mask) >= args.gripper_overlap:
                filtered_gripper += 1
                continue
            candidates.append(Candidate(box=box, score=score))

        arrays = target_arrays(*episode_key)
        if arrays is not None and frame < len(arrays["visible"]) and arrays["visible"][frame]:
            cx, cy, width, height = arrays["bbox"][frame]
            anchor_box = np.asarray(
                [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
                dtype=np.float32,
            )
            if width > 0 and height > 0:
                candidates.append(Candidate(anchor_box, 1.0, anchor=True))
                target_anchors += 1

        candidates = _merge_class_agnostic(candidates, args.dedupe_iou)
        fused_boxes += len(candidates)
        existing = records_by_episode[episode_key].get(frame)
        if existing is None:
            records_by_episode[episode_key][frame] = FrameRecord(
                dataset=episode_key[0],
                episode=episode_key[1],
                frame=frame,
                image=image,
                job_status=str(job["status"]),
                raw_count=len(raw_candidates),
                boxes=candidates,
            )
        else:
            existing.boxes = _merge_class_agnostic(
                [*existing.boxes, *candidates], args.dedupe_iou
            )
            existing.raw_count = max(existing.raw_count, len(raw_candidates))
            if job["status"] == "skipped":
                existing.job_status = "skipped"

    # Mark proposals supported by a neighboring sparse frame. Anchors always
    # survive, while low-confidence detector-only boxes require this support.
    for frames in records_by_episode.values():
        ordered = sorted(frames)
        for index, frame in enumerate(ordered):
            neighbors = [
                frames[other].boxes
                for other in ordered[max(0, index - 2) : index + 3]
                if other != frame and abs(other - frame) <= args.temporal_gap
            ]
            for candidate in frames[frame].boxes:
                if candidate.anchor:
                    candidate.temporal = True
                    continue
                candidate.temporal = any(
                    _related(candidate.box, other.box)
                    for group in neighbors
                    for other in group
                )

    selected: list[FrameRecord] = []
    rejected_unstable = 0
    for frames in records_by_episode.values():
        positives: list[FrameRecord] = []
        negatives: list[FrameRecord] = []
        for record in frames.values():
            kept = [
                item
                for item in record.boxes
                if item.anchor
                or item.score >= args.single_frame_confidence
                or (item.temporal and item.score >= args.temporal_confidence)
            ]
            rejected_unstable += len(record.boxes) - len(kept)
            record.boxes = kept
            if kept:
                positives.append(record)
            elif record.raw_count == 0 or record.job_status == "skipped":
                negatives.append(record)
        selected.extend(_even_diverse_sample(positives, args.positives_per_episode))
        hard_negatives = sorted(
            negatives,
            key=lambda item: (item.job_status == "skipped", item.raw_count),
            reverse=True,
        )[: args.negatives_per_episode]
        selected.extend(hard_negatives)

    split_counts = {split: {"images": 0, "boxes": 0, "negative_images": 0} for split in ("train", "val", "test")}
    source_episodes = {split: set() for split in split_counts}
    label_areas: list[float] = []
    for record in sorted(selected, key=lambda item: (item.dataset, item.episode, item.frame)):
        split = _episode_split(record.dataset, record.episode)
        source_episodes[split].add((record.dataset, record.episode))
        dataset_slug = record.dataset.removeprefix("pingti-single-arm-pick-apricot-")
        stem = f"{dataset_slug}-ep{record.episode:06d}-f{record.frame:06d}"
        destination = partial / "images" / split / f"{stem}.jpg"
        _safe_link(record.image, destination)
        labels: list[str] = []
        for candidate in record.boxes:
            cx, cy, width, height = _center_size(candidate.box)
            labels.append(f"0 {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}")
            label_areas.append(width * height)
        (partial / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
        )
        split_counts[split]["images"] += 1
        split_counts[split]["boxes"] += len(labels)
        split_counts[split]["negative_images"] += int(not labels)

    data_yaml = (
        f"path: {json.dumps(str(output))}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: apricot\n"
    )
    (partial / "data.yaml").write_text(data_yaml, encoding="utf-8")
    manifest = {
        "schema_version": "plastic-apricot-detector-auto-v1",
        "source_workspace": str(workspace),
        "target_export": args.target_export,
        "split_unit": "dataset_episode",
        "splits": split_counts,
        "episodes": {split: len(values) for split, values in source_episodes.items()},
        "total_images": sum(value["images"] for value in split_counts.values()),
        "total_boxes": sum(value["boxes"] for value in split_counts.values()),
        "raw_boxes": raw_boxes,
        "fused_boxes": fused_boxes,
        "target_anchor_observations": target_anchors,
        "filtered_gripper_boxes": filtered_gripper,
        "rejected_unstable_boxes": rejected_unstable,
        "box_area_percentiles": (
            {
                str(percentile): float(np.percentile(label_areas, percentile))
                for percentile in (1, 5, 25, 50, 75, 95, 99)
            }
            if label_areas
            else {}
        ),
        "parameters": {
            key: value
            for key, value in vars(args).items()
            if key not in {"workspace", "output"}
        },
    }
    (partial / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    partial.rename(output)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--target-export", default="apricot-all-single-arm-target-only-current-2383"
    )
    parser.add_argument("--raw-confidence", type=float, default=0.08)
    parser.add_argument("--temporal-confidence", type=float, default=0.16)
    parser.add_argument("--single-frame-confidence", type=float, default=0.40)
    parser.add_argument("--dedupe-iou", type=float, default=0.70)
    parser.add_argument("--temporal-gap", type=int, default=10)
    parser.add_argument("--maximum-box-area", type=float, default=0.25)
    parser.add_argument("--gripper-overlap", type=float, default=0.45)
    parser.add_argument("--positives-per-episode", type=int, default=32)
    parser.add_argument("--negatives-per-episode", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(build(parse_args()), indent=2, default=str))
