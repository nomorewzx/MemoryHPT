#!/usr/bin/env python3
"""Extract confirmed rollout false-positive tracks as YOLO hard negatives.

The script crops only the tracked false-positive region.  A full wrist frame may
contain real jujubes, so assigning an empty label to the whole frame would teach
the detector that real fruit is background.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def parse_segment(value: str) -> tuple[str, int, int, str]:
    parts = value.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected RUN:START:END:KIND")
    run, start, end, kind = parts
    return run, int(start), int(end), kind


def load_tracker(path: Path) -> dict[int, dict]:
    result: dict[int, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            result[int(record["step"])] = record.get("snapshot", record)
    return result


def crop_box(
    frame, bbox_cxcywh: list[float], padding_fraction: float
) -> tuple[object, list[int]]:
    height, width = frame.shape[:2]
    cx, cy, box_width, box_height = map(float, bbox_cxcywh)
    scale = 1.0 + 2.0 * padding_fraction
    box_width *= scale
    box_height *= scale
    x1 = max(0, int(round((cx - box_width / 2.0) * width)))
    y1 = max(0, int(round((cy - box_height / 2.0) * height)))
    x2 = min(width, int(round((cx + box_width / 2.0) * width)))
    y2 = min(height, int(round((cy + box_height / 2.0) * height)))
    return frame[y1:y2, x1:x2], [x1, y1, x2, y2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-data", type=Path, required=True)
    parser.add_argument(
        "--negative-segment",
        action="append",
        type=parse_segment,
        required=True,
        help="Confirmed false-positive segment RUN:START:END:KIND.",
    )
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--padding-fraction", type=float, default=0.08)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    image_dir = output / "images" / "train"
    label_dir = output / "labels" / "train"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for run, start, end, kind in args.negative_segment:
        run_dir = args.rollout_root.expanduser().resolve() / run
        tracker = load_tracker(run_dir / "tracker.jsonl")
        capture = cv2.VideoCapture(str(run_dir / "wrist.mp4"))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open {run_dir / 'wrist.mp4'}")
        for step in range(start, end + 1, args.stride):
            snapshot = tracker.get(step)
            if not snapshot or not snapshot.get("target_valid", False):
                continue
            bbox = snapshot.get("bbox_cxcywh", [0.0, 0.0, 0.0, 0.0])
            if float(bbox[2]) <= 0.0 or float(bbox[3]) <= 0.0:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, step)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"cannot decode {run} frame {step}")
            crop, crop_xyxy = crop_box(frame, bbox, args.padding_fraction)
            if crop.size == 0:
                continue
            stem = f"{run}-f{step:06d}-{kind}"
            image_path = image_dir / f"{stem}.jpg"
            label_path = label_dir / f"{stem}.txt"
            if not cv2.imwrite(str(image_path), crop):
                raise RuntimeError(f"cannot write {image_path}")
            label_path.write_text("", encoding="utf-8")
            manifest.append(
                {
                    "image": str(image_path),
                    "label": str(label_path),
                    "label_kind": "empty_hard_negative",
                    "false_positive_kind": kind,
                    "source_run": run,
                    "source_frame": step,
                    "source_bbox_cxcywh": bbox,
                    "crop_xyxy": crop_xyxy,
                    "target_instance_id": snapshot.get("target_instance_id"),
                }
            )
        capture.release()

    with (output / "manifest.jsonl").open("w", encoding="utf-8") as handle:
        for record in manifest:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    base_data = args.base_data.expanduser().resolve()
    base_root = base_data.parent
    combined_yaml = "\n".join(
        [
            f'path: "{base_root}"',
            "train:",
            "  - images/train",
            f'  - "{image_dir}"',
            "val: images/val",
            "test: images/test",
            "names:",
            "  0: jujube",
            "",
        ]
    )
    (output / "data_with_hard_negatives.yaml").write_text(
        combined_yaml, encoding="utf-8"
    )
    summary = {
        "schema_version": "jujube-rollout-hard-negatives-v1",
        "base_data": str(base_data),
        "images": len(manifest),
        "segments": [
            {"run": run, "start": start, "end": end, "kind": kind}
            for run, start, end, kind in args.negative_segment
        ],
        "stride": args.stride,
        "padding_fraction": args.padding_fraction,
        "combined_data": str(output / "data_with_hard_negatives.yaml"),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
