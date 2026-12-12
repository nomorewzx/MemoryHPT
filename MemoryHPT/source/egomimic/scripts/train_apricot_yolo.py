"""Fine-tune a lightweight, single-class YOLO detector for plastic Apricots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.project / args.name / "weights" / "last.pt" if args.resume else args.model
    model = YOLO(str(model_path))
    result = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch_size,
        workers=args.workers,
        device=args.device,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        patience=args.patience,
        fraction=args.fraction,
        cache=False,
        amp=args.device != "cpu",
        seed=42,
        deterministic=True,
        single_cls=True,
        plots=True,
        verbose=True,
    )
    summary = {
        "save_dir": str(result.save_dir),
        "results": getattr(result, "results_dict", {}),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
