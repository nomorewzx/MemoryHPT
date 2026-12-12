#!/usr/bin/env python3
"""Validate target intervals against History-8/current-target training windows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _episode_key(cycle: dict[str, Any]) -> tuple[str, int]:
    return str(cycle["dataset"]), int(cycle["episode_index"])


def _sidecar_path(root: Path, dataset: str, episode: int) -> Path:
    return root / "episodes" / f"{dataset}-episode-{episode:06d}.npz"


def validate(sidecar_root: Path, *, action_horizon: int, history_horizon: int) -> dict[str, Any]:
    cycles_path = sidecar_root / "cycles.jsonl"
    cycles = [json.loads(line) for line in cycles_path.read_text().splitlines() if line]
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for cycle in cycles:
        grouped[_episode_key(cycle)].append(cycle)

    direct_switches: list[dict[str, Any]] = []
    action_windows_crossing_targets = 0
    action_window_examples: list[dict[str, Any]] = []
    invalid_intervals: list[dict[str, Any]] = []
    transition_gaps: list[int] = []
    total_frames = 0
    target_frames = 0

    for (dataset, episode), episode_cycles in sorted(grouped.items()):
        path = _sidecar_path(sidecar_root, dataset, episode)
        with np.load(path, allow_pickle=False) as payload:
            valid = np.asarray(payload["target_valid"], dtype=np.uint8)
        total_frames += len(valid)
        target_frames += int(valid.sum())
        covered = np.zeros(len(valid), dtype=np.uint8)
        ordered = sorted(
            episode_cycles,
            key=lambda item: int(item["target_condition_start_frame"]),
        )
        for cycle in ordered:
            start = int(cycle["target_condition_start_frame"])
            end = int(cycle["condition_end_frame"])
            if not (0 <= start <= end < len(valid)):
                invalid_intervals.append(
                    {"job_id": cycle["job_id"], "reason": "out_of_bounds", "start": start, "end": end}
                )
                continue
            if np.any(covered[start : end + 1]):
                invalid_intervals.append(
                    {"job_id": cycle["job_id"], "reason": "overlap", "start": start, "end": end}
                )
            if not np.all(valid[start : end + 1] == 1):
                invalid_intervals.append(
                    {"job_id": cycle["job_id"], "reason": "valid_hole", "start": start, "end": end}
                )
            covered[start : end + 1] = 1
        if not np.array_equal(covered, valid):
            invalid_intervals.append(
                {"dataset": dataset, "episode": episode, "reason": "valid_outside_cycles"}
            )

        for previous, current in zip(ordered, ordered[1:]):
            previous_end = int(previous["condition_end_frame"])
            current_start = int(current["target_condition_start_frame"])
            gap = current_start - previous_end - 1
            transition_gaps.append(gap)
            if gap < 1 or (gap > 0 and np.any(valid[previous_end + 1 : current_start])):
                direct_switches.append(
                    {
                        "dataset": dataset,
                        "episode": episode,
                        "previous_job": previous["job_id"],
                        "next_job": current["job_id"],
                        "previous_end": previous_end,
                        "next_start": current_start,
                        "no_target_gap_frames": gap,
                    }
                )

            first_anchor = max(0, current_start - action_horizon + 1)
            last_anchor = previous_end
            crossing = max(0, last_anchor - first_anchor + 1)
            action_windows_crossing_targets += crossing
            if crossing and len(action_window_examples) < 20:
                action_window_examples.append(
                    {
                        "dataset": dataset,
                        "episode": episode,
                        "anchor_range": [first_anchor, last_anchor],
                        "previous_job": previous["job_id"],
                        "next_job": current["job_id"],
                        "no_target_gap_frames": gap,
                    }
                )

    result = {
        "schema_version": "jujube-target-condition-history8-safe-check-v1",
        "history_horizon": history_horizon,
        "history_target_tokens": "current-only; target condition is not part of camera history",
        "action_horizon": action_horizon,
        "episodes_with_accepted_targets": len(grouped),
        "accepted_cycles": len(cycles),
        "frames": total_frames,
        "target_frames": target_frames,
        "target_fraction": target_frames / total_frames,
        "transitions_between_targets": len(transition_gaps),
        "minimum_no_target_gap_frames": min(transition_gaps) if transition_gaps else None,
        "action_windows_crossing_targets": action_windows_crossing_targets,
        "action_window_examples": action_window_examples,
        "direct_target_switches": direct_switches,
        "invalid_intervals": invalid_intervals,
        "passes": not direct_switches and not invalid_intervals,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action-horizon", type=int, default=100)
    parser.add_argument("--history-horizon", type=int, default=8)
    args = parser.parse_args()
    result = validate(
        args.sidecar_root.expanduser().resolve(),
        action_horizon=args.action_horizon,
        history_horizon=args.history_horizon,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passes"]:
        raise SystemExit("Jujube target-condition History-8 safe check failed")


if __name__ == "__main__":
    main()
