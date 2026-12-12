"""Convert static HPT Transformer ONNX components for RK3588."""

from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


MODELS = {
    "tokens-no-mask": (
        "hpt_history8_tokens_no_mask.onnx",
        "hpt_history8_tokens_no_mask_fp16.rknn",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load"],
        [
            [1, 8, 1, 300, 256],
            [1, 8, 1, 300, 256],
            [1, 1, 6],
            [1, 1, 6],
        ],
    ),
    "tokens": (
        "hpt_history8_tokens.onnx",
        "hpt_history8_tokens_fp16.rknn",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load", "history_mask"],
        [
            [1, 8, 1, 300, 256],
            [1, 8, 1, 300, 256],
            [1, 1, 6],
            [1, 1, 6],
            [1, 8],
        ],
    ),
    "trunk": (
        "hpt_trunk.onnx",
        "hpt_trunk_fp16.rknn",
        ["tokens"],
        [[1, 144, 256]],
    ),
    "features": (
        "hpt_history8_features.onnx",
        "hpt_history8_features_fp16.rknn",
        ["front_img_1", "front_img_2", "joint_pos", "joint_load", "history_mask"],
        [
            [1, 8, 1, 300, 256],
            [1, 8, 1, 300, 256],
            [1, 1, 6],
            [1, 1, 6],
            [1, 8],
        ],
    ),
    "flow-step": (
        "hpt_flow_step.onnx",
        "hpt_flow_step_fp16.rknn",
        ["noisy_action", "timestep", "condition"],
        [[1, 100, 6], [1], [1, 64, 256]],
    ),
}


def checked(stage: str, status: int) -> None:
    if status != 0:
        raise RuntimeError(f"RKNN {stage} failed with status {status}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--component",
        choices=(
            "tokens",
            "tokens-no-mask",
            "trunk",
            "features",
            "flow-step",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--native-onnx-io",
        action="store_true",
        help=(
            "Let RKNN read the static input metadata directly from ONNX. "
            "This avoids an RKNN Toolkit 2.3.x constant-folding failure seen "
            "when the same static shapes are supplied again to load_onnx()."
        ),
    )
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    components = MODELS if args.component == "all" else {args.component: MODELS[args.component]}

    for component, (onnx_name, rknn_name, names, shapes) in components.items():
        onnx_path = onnx_dir / onnx_name
        output_path = output_dir / rknn_name
        print(f"converting {component}: {onnx_path} -> {output_path}", flush=True)
        rknn = RKNN(verbose=args.verbose)
        try:
            checked(
                "config",
                rknn.config(target_platform="rk3588", optimization_level=3),
            )
            if args.native_onnx_io:
                load_status = rknn.load_onnx(model=str(onnx_path))
            else:
                load_status = rknn.load_onnx(
                    model=str(onnx_path), inputs=names, input_size_list=shapes
                )
            checked("load_onnx", load_status)
            checked("build", rknn.build(do_quantization=False))
            checked("export", rknn.export_rknn(str(output_path)))
        finally:
            rknn.release()
        print(f"exported {output_path} ({output_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
