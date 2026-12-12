#!/usr/bin/env python3
"""Build A->B counterfactual clips from real Apricot detections.

``A`` is the human-reviewed/SAM2 target in the dense target-condition sidecar.
``B`` is a different, same-frame Apricot candidate retained by the YOLO-world
prelabel pass.  B must remain spatially distinct from A and associate across a
short contiguous sequence.  This deliberately avoids synthetic bbox shifts.

The generated B boxes are detector observations, not human annotations.  The
optional contact sheets are therefore part of the validation contract: audit
them before treating the manifest as a hard counterfactual benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


EPISODE_RE = re.compile(r"^(?P<dataset>.+)_episode_(?P<index>[0-9]{6})\.zarr$")


def bbox_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a]
    bx1, by1, bx2, by2 = [float(value) for value in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return 0.0 if union <= 0.0 else intersection / union


def cxcywh_to_xyxy(box: Iterable[float]) -> list[float]:
    cx, cy, width, height = [float(value) for value in box]
    return [
        cx - width / 2.0,
        cy - height / 2.0,
        cx + width / 2.0,
        cy + height / 2.0,
    ]


def xyxy_to_cxcywh(box: Iterable[float]) -> list[float]:
    x1, y1, x2, y2 = [float(value) for value in box]
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


def center_distance(a: Iterable[float], b: Iterable[float]) -> float:
    acx, acy, _, _ = xyxy_to_cxcywh(a)
    bcx, bcy, _, _ = xyxy_to_cxcywh(b)
    return math.hypot(acx - bcx, acy - bcy)


def association_score(a: dict[str, Any], b: dict[str, Any]) -> float:
    acx, acy, aw, ah = xyxy_to_cxcywh(a["bbox"])
    bcx, bcy, bw, bh = xyxy_to_cxcywh(b["bbox"])
    distance = math.hypot(acx - bcx, acy - bcy)
    area_a = max(1e-6, aw * ah)
    area_b = max(1e-6, bw * bh)
    size_score = math.exp(-abs(math.log(area_a / area_b)))
    motion_score = math.exp(-0.5 * (distance / 0.22) ** 2)
    return max(bbox_iou(a["bbox"], b["bbox"]), motion_score * size_score)


def _allowed_episodes(root: Path | None) -> set[tuple[str, int]] | None:
    if root is None:
        return None
    allowed: set[tuple[str, int]] = set()
    for path in root.expanduser().resolve().iterdir():
        match = EPISODE_RE.match(path.name)
        if match:
            allowed.add((match.group("dataset"), int(match.group("index"))))
    if not allowed:
        raise ValueError(f"No episode Zarrs found under {root}")
    return allowed


def _sidecar_path(root: Path, dataset: str, episode_index: int) -> Path:
    return root / "episodes" / f"{dataset}-episode-{episode_index:06d}.npz"


@dataclass
class Track:
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def last(self) -> dict[str, Any]:
        return self.entries[-1]


def _eligible_candidates(
    candidates: list[dict[str, Any]],
    target_xyxy: list[float],
    *,
    min_detector_score: float,
    min_center_distance: float,
    max_target_iou: float,
    border_margin: float,
) -> list[dict[str, Any]]:
    eligible = []
    for candidate in candidates:
        bbox = [float(value) for value in candidate.get("bbox", [])]
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            continue
        if (
            x1 < border_margin
            or y1 < border_margin
            or x2 > 1.0 - border_margin
            or y2 > 1.0 - border_margin
        ):
            continue
        score = float(candidate.get("detector_score", 0.0))
        if score < min_detector_score:
            continue
        if bbox_iou(bbox, target_xyxy) > max_target_iou:
            continue
        if center_distance(bbox, target_xyxy) < min_center_distance:
            continue
        eligible.append({**candidate, "bbox": bbox, "detector_score": score})
    return eligible


def _build_tracks(
    frame_candidates: list[tuple[int, list[dict[str, Any]]]],
    *,
    max_gap_frames: int,
    min_association_score: float,
) -> list[Track]:
    tracks: list[Track] = []
    for frame, candidates in frame_candidates:
        active = [
            index
            for index, track in enumerate(tracks)
            if frame - int(track.last["frame"]) <= max_gap_frames
        ]
        pairs = []
        for track_index in active:
            for candidate_index, candidate in enumerate(candidates):
                score = association_score(tracks[track_index].last, candidate)
                if score >= min_association_score:
                    pairs.append((score, track_index, candidate_index))
        used_tracks: set[int] = set()
        used_candidates: set[int] = set()
        for score, track_index, candidate_index in sorted(pairs, reverse=True):
            if track_index in used_tracks or candidate_index in used_candidates:
                continue
            entry = {**candidates[candidate_index], "frame": int(frame)}
            entry["association_score"] = float(score)
            tracks[track_index].entries.append(entry)
            used_tracks.add(track_index)
            used_candidates.add(candidate_index)
        for candidate_index, candidate in enumerate(candidates):
            if candidate_index not in used_candidates:
                tracks.append(Track(entries=[{**candidate, "frame": int(frame)}]))
    return tracks


def _contiguous_runs(entries: list[dict[str, Any]], max_gap_frames: int):
    run: list[dict[str, Any]] = []
    for entry in entries:
        if run and int(entry["frame"]) - int(run[-1]["frame"]) > max_gap_frames:
            yield run
            run = []
        run.append(entry)
    if run:
        yield run


def _best_window(
    tracks: list[Track],
    *,
    min_samples: int,
    max_samples: int,
    min_duration_frames: int,
    max_gap_frames: int,
) -> list[dict[str, Any]] | None:
    windows = []
    for track in tracks:
        for run in _contiguous_runs(track.entries, max_gap_frames):
            if len(run) < min_samples:
                continue
            for start in range(len(run)):
                window = run[start : start + max_samples]
                if len(window) < min_samples:
                    continue
                duration = int(window[-1]["frame"]) - int(window[0]["frame"])
                if duration < min_duration_frames:
                    continue
                mean_score = float(
                    np.mean([entry["detector_score"] for entry in window])
                )
                mean_association = float(
                    np.mean(
                        [entry.get("association_score", 1.0) for entry in window[1:]]
                        or [1.0]
                    )
                )
                rank = (len(window), mean_score, mean_association)
                windows.append((rank, window))
    return max(windows, key=lambda item: item[0])[1] if windows else None


def _velocity(boxes: np.ndarray, frames: np.ndarray, fps: float) -> np.ndarray:
    if len(boxes) == 1:
        return np.zeros_like(boxes)
    seconds = frames.astype(np.float64) / float(fps)
    return np.gradient(boxes.astype(np.float64), seconds, axis=0).astype(np.float32)


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    db_path = args.database.expanduser().resolve()
    sidecar_root = args.sidecar_root.expanduser().resolve()
    allowed = _allowed_episodes(args.episode_root)
    query = """
        SELECT j.id AS job_id, j.cycle_start, j.cycle_end,
               d.name AS dataset, d.fps,
               e.episode_index, e.right_video, e.right_from_timestamp,
               p.status AS proposal_status, p.frames_json
        FROM jobs AS j
        JOIN episodes AS e ON e.id = j.episode_id
        JOIN datasets AS d ON d.id = e.dataset_id
        JOIN prelabel_proposals AS p ON p.job_id = j.id
        WHERE j.status = 'accepted'
        ORDER BY d.name, e.episode_index, j.cycle_index
    """
    clips = []
    audited_jobs = 0
    jobs_with_candidates = 0
    sidecar_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        for row in connection.execute(query):
            key = (str(row["dataset"]), int(row["episode_index"]))
            if allowed is not None and key not in allowed:
                continue
            audited_jobs += 1
            if key not in sidecar_cache:
                path = _sidecar_path(sidecar_root, *key)
                if not path.is_file():
                    continue
                with np.load(path) as arrays:
                    sidecar_cache[key] = {
                        name: np.asarray(arrays[name])
                        for name in (
                            "target_bbox_wrist",
                            "target_valid",
                            "target_visible",
                            "target_age",
                            "target_velocity",
                        )
                    }
            sidecar = sidecar_cache[key]
            records = json.loads(row["frames_json"])
            frame_candidates = []
            target_by_frame: dict[int, dict[str, Any]] = {}
            total_eligible = 0
            for record in records:
                frame = int(record["frame"])
                if frame < 0 or frame >= len(sidecar["target_valid"]):
                    continue
                if not (
                    bool(sidecar["target_valid"][frame])
                    and bool(sidecar["target_visible"][frame])
                ):
                    continue
                target_cxcywh = sidecar["target_bbox_wrist"][frame].astype(float)
                target_xyxy = cxcywh_to_xyxy(target_cxcywh)
                raw_candidates = list(record.get("candidates", []))
                target_matches = [
                    candidate
                    for candidate in raw_candidates
                    if float(candidate.get("detector_score", 0.0))
                    >= args.min_target_detector_score
                    and bbox_iou(candidate.get("bbox", [0, 0, 0, 0]), target_xyxy)
                    >= args.min_target_detector_iou
                ]
                if not target_matches:
                    continue
                target_detector_iou = max(
                    bbox_iou(candidate["bbox"], target_xyxy)
                    for candidate in target_matches
                )
                candidates = _eligible_candidates(
                    raw_candidates,
                    target_xyxy,
                    min_detector_score=args.min_detector_score,
                    min_center_distance=args.min_center_distance,
                    max_target_iou=args.max_target_iou,
                    border_margin=args.border_margin,
                )
                if candidates:
                    total_eligible += len(candidates)
                    frame_candidates.append((frame, candidates))
                target_by_frame[frame] = {
                    "bbox": target_cxcywh.tolist(),
                    "age_s": float(sidecar["target_age"][frame]),
                    "velocity": sidecar["target_velocity"][frame].astype(float).tolist(),
                    "detector_iou": float(target_detector_iou),
                }
            if total_eligible == 0:
                continue
            jobs_with_candidates += 1
            tracks = _build_tracks(
                frame_candidates,
                max_gap_frames=args.max_gap_frames,
                min_association_score=args.min_association_score,
            )
            window = _best_window(
                tracks,
                min_samples=args.min_samples,
                max_samples=args.max_samples,
                min_duration_frames=round(args.min_duration_s * float(row["fps"])),
                max_gap_frames=args.max_gap_frames,
            )
            if window is None:
                continue
            frames = np.asarray([entry["frame"] for entry in window], dtype=np.int64)
            b_boxes = np.asarray(
                [xyxy_to_cxcywh(entry["bbox"]) for entry in window], dtype=np.float32
            )
            b_velocity = _velocity(b_boxes, frames, float(row["fps"]))
            samples = []
            for entry, box, velocity in zip(window, b_boxes, b_velocity):
                frame = int(entry["frame"])
                a = target_by_frame[frame]
                b_condition = [1.0, *box.tolist(), 0.0, *velocity.tolist()]
                a_condition = [1.0, *a["bbox"], a["age_s"], *a["velocity"]]
                samples.append(
                    {
                        "frame": frame,
                        "target_a_condition": a_condition,
                        "target_a_detector_iou": a["detector_iou"],
                        "target_b_condition": b_condition,
                        "target_b_bbox_xyxy": entry["bbox"],
                        "target_b_detector_score": float(entry["detector_score"]),
                        "target_b_source_label": str(entry.get("source_label", "")),
                        "association_score": float(entry.get("association_score", 1.0)),
                        "center_distance": center_distance(
                            entry["bbox"], cxcywh_to_xyxy(a["bbox"])
                        ),
                    }
                )
            clips.append(
                {
                    "job_id": str(row["job_id"]),
                    "dataset": key[0],
                    "episode_index": key[1],
                    "episode_name": f"{key[0]}_episode_{key[1]:06d}",
                    "fps": float(row["fps"]),
                    "right_video": str(row["right_video"]),
                    "right_from_timestamp": float(row["right_from_timestamp"]),
                    "proposal_status": str(row["proposal_status"]),
                    "start_frame": int(frames[0]),
                    "end_frame": int(frames[-1]),
                    "duration_s": float((frames[-1] - frames[0]) / float(row["fps"])),
                    "mean_detector_score": float(
                        np.mean([sample["target_b_detector_score"] for sample in samples])
                    ),
                    "mean_center_distance": float(
                        np.mean([sample["center_distance"] for sample in samples])
                    ),
                    "samples": samples,
                }
            )

    clips.sort(
        key=lambda clip: (
            clip["mean_detector_score"],
            clip["duration_s"],
            clip["mean_center_distance"],
        ),
        reverse=True,
    )
    if args.max_clips is not None:
        clips = clips[: args.max_clips]
    return {
        "schema_version": "real-apricot-a-to-b-counterfactual-v1",
        "semantics": {
            "target_a": "human-reviewed dense SAM2 target condition",
            "target_b": "different same-frame YOLO-world fruit candidate, temporally associated",
            "warning": "B is detector-derived; contact-sheet audit is required before hard evaluation",
        },
        "inputs": {
            "database": str(db_path),
            "sidecar_root": str(sidecar_root),
            "episode_root": None
            if args.episode_root is None
            else str(args.episode_root.expanduser().resolve()),
        },
        "filters": {
            "min_detector_score": args.min_detector_score,
            "min_center_distance": args.min_center_distance,
            "max_target_iou": args.max_target_iou,
            "min_target_detector_iou": args.min_target_detector_iou,
            "min_target_detector_score": args.min_target_detector_score,
            "border_margin": args.border_margin,
            "min_association_score": args.min_association_score,
            "max_gap_frames": args.max_gap_frames,
            "min_samples": args.min_samples,
            "max_samples": args.max_samples,
            "min_duration_s": args.min_duration_s,
        },
        "summary": {
            "allowed_episodes": None if allowed is None else len(allowed),
            "audited_jobs": audited_jobs,
            "jobs_with_alternative_candidates": jobs_with_candidates,
            "clips": len(clips),
            "samples": sum(len(clip["samples"]) for clip in clips),
            "proposal_status": {
                status: sum(clip["proposal_status"] == status for clip in clips)
                for status in sorted({clip["proposal_status"] for clip in clips})
            },
        },
        "clips": clips,
    }


def _draw_contact_sheets(
    manifest: dict[str, Any], output_dir: Path, *, clips_per_sheet: int = 16
) -> None:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    captures: dict[str, Any] = {}
    try:
        for clip_index, clip in enumerate(manifest["clips"]):
            sample = clip["samples"][len(clip["samples"]) // 2]
            video = clip["right_video"]
            capture = captures.setdefault(video, cv2.VideoCapture(video))
            timestamp = float(clip["right_from_timestamp"]) + float(sample["frame"]) / float(
                clip["fps"]
            )
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, image = capture.read()
            if not ok:
                continue
            height, width = image.shape[:2]
            a = cxcywh_to_xyxy(sample["target_a_condition"][1:5])
            b = sample["target_b_bbox_xyxy"]
            for bbox, color, label in ((a, (0, 220, 0), "A"), (b, (255, 0, 255), "B")):
                x1, y1, x2, y2 = bbox
                p1 = (round(x1 * width), round(y1 * height))
                p2 = (round(x2 * width), round(y2 * height))
                cv2.rectangle(image, p1, p2, color, 3)
                cv2.putText(
                    image,
                    label,
                    (p1[0], max(20, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            caption = f"#{clip_index} {clip['job_id']} f{sample['frame']} B={sample['target_b_detector_score']:.2f}"
            cv2.rectangle(image, (0, 0), (width, 34), (0, 0, 0), -1)
            cv2.putText(
                image,
                caption,
                (7, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cells.append(cv2.resize(image, (480, 360), interpolation=cv2.INTER_AREA))
    finally:
        for capture in captures.values():
            capture.release()

    columns, rows = 4, 4
    for page, start in enumerate(range(0, len(cells), clips_per_sheet)):
        selected = cells[start : start + clips_per_sheet]
        canvas = np.full((rows * 360, columns * 480, 3), 32, dtype=np.uint8)
        for offset, cell in enumerate(selected):
            row, column = divmod(offset, columns)
            canvas[row * 360 : (row + 1) * 360, column * 480 : (column + 1) * 480] = cell
        cv2.imwrite(str(output_dir / f"counterfactual_candidates_{page:03d}.jpg"), canvas)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument(
        "--episode-root",
        type=Path,
        default=None,
        help="Optional Zarr root restricting the manifest to its episodes.",
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--contact-sheet-dir", type=Path, default=None)
    parser.add_argument("--min-detector-score", type=float, default=0.25)
    parser.add_argument("--min-center-distance", type=float, default=0.12)
    parser.add_argument("--max-target-iou", type=float, default=0.10)
    parser.add_argument("--min-target-detector-iou", type=float, default=0.25)
    parser.add_argument("--min-target-detector-score", type=float, default=0.15)
    parser.add_argument("--border-margin", type=float, default=0.01)
    parser.add_argument("--min-association-score", type=float, default=0.25)
    parser.add_argument("--max-gap-frames", type=int, default=10)
    parser.add_argument("--min-samples", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=13)
    parser.add_argument("--min-duration-s", type=float, default=0.5)
    parser.add_argument("--max-clips", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_manifest(args)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.contact_sheet_dir is not None:
        _draw_contact_sheets(manifest, args.contact_sheet_dir)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
