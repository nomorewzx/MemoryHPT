"""Inspect a checkpoint or predict one action chunk from a prepared NPZ sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from .policy import MemoryHPTPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--embodiment", required=True, help="Training domain stored in the checkpoint"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument(
        "--input-npz", help="Unbatched, unnormalized transformed observation"
    )
    parser.add_argument(
        "--output-npy", help="Destination for the predicted action chunk"
    )
    args = parser.parse_args()
    if bool(args.input_npz) != bool(args.output_npy):
        parser.error("--input-npz and --output-npy must be supplied together")
    if not args.describe and not args.input_npz:
        parser.error("Choose --describe or supply --input-npz and --output-npy")
    policy = MemoryHPTPolicy.from_checkpoint(
        args.checkpoint,
        embodiment=args.embodiment,
        device=args.device,
        precision=args.precision,
    )
    if args.describe:
        print(json.dumps(policy.describe(), indent=2))
    if args.input_npz:
        with np.load(args.input_npz, allow_pickle=False) as sample:
            actions = policy.predict(dict(sample))
        output = Path(args.output_npy)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, actions)
        print(f"Predicted action chunk: shape={actions.shape}, output={output}")


if __name__ == "__main__":
    main()
