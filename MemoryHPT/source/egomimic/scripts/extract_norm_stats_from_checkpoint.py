#!/usr/bin/env python3
"""Export normalization statistics embedded in an EgoVerse checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["hyper_parameters"]["data_schematic_state"]
    stats = state.get("norm_stats")
    if not stats:
        raise ValueError(f"No norm_stats in {args.checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "norm_stats.json"
    payload = {
        "stats": _jsonable(stats),
        "source_checkpoint": str(args.checkpoint.resolve()),
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
