"""Convert static HPT camera-encoder ONNX models to RK3588 RKNN models."""

from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


def checked(stage: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"RKNN {stage} failed with status {status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    for camera_key in ("front_img_1", "front_img_2"):
        onnx_path = onnx_dir / f"{camera_key}_{args.width}x{args.height}.onnx"
        output_path = output_dir / f"{camera_key}_{args.width}x{args.height}_fp16.rknn"
        print(f"converting {onnx_path} -> {output_path}", flush=True)
        rknn = RKNN(verbose=args.verbose)
        try:
            checked(
                "config",
                rknn.config(
                    target_platform="rk3588",
                    optimization_level=3,
                ),
            )
            checked(
                "load_onnx",
                rknn.load_onnx(
                    model=str(onnx_path),
                    inputs=["image"],
                    input_size_list=[[1, 3, args.height, args.width]],
                ),
            )
            checked("build", rknn.build(do_quantization=False))
            checked("export", rknn.export_rknn(str(output_path)))
        finally:
            rknn.release()
        print(f"exported {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
