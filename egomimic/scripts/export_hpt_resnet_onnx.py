"""Export the camera encoders embedded in an HPT checkpoint to static ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from egomimic.pl_utils.pl_model import ModelWrapper


class CameraEncoderForExport(torch.nn.Module):
    """Adapt HPT's six-dimensional camera interface to NCHW."""

    def __init__(self, encoder: torch.nn.Module) -> None:
        super().__init__()
        self.backbone = encoder.net
        self.proj = encoder.proj

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Keep the export graph static and simple for RKNN Toolkit2. HPT's
        # six-dimensional wrapper reduces to these exact operations for a
        # single current frame.
        features = self.backbone(image)
        features = features.flatten(2).transpose(1, 2)
        return self.proj(features)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    torch.set_num_threads(8)
    wrapper = ModelWrapper.load_from_checkpoint(
        str(Path(args.checkpoint).expanduser()),
        weights_only=False,
        map_location="cpu",
    )
    wrapper.eval()
    policy = wrapper.model.nets["policy"]
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    example = torch.rand(1, 3, args.height, args.width)
    if wrapper.model.eval_image_augs:
        example = wrapper.model.eval_image_augs(example)

    for camera_key in ("front_img_1", "front_img_2"):
        module = CameraEncoderForExport(policy.encoders[camera_key]).eval()
        output_path = output_dir / f"{camera_key}_{args.width}x{args.height}.onnx"
        with torch.inference_mode():
            reference = module(example)
            torch.onnx.export(
                module,
                (example,),
                str(output_path),
                input_names=["image"],
                output_names=["features"],
                opset_version=args.opset,
                do_constant_folding=True,
                dynamo=False,
            )
        print(
            f"exported {camera_key}: {output_path} "
            f"input={tuple(example.shape)} output={tuple(reference.shape)} "
            f"mean={reference.mean().item():.8f} std={reference.std().item():.8f}"
        )
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(output_path), providers=["CPUExecutionProvider"]
            )
            actual = session.run(None, {"image": example.numpy()})[0]
            expected = reference.numpy()
            print(
                f"validated {camera_key}: "
                f"max_abs={np.max(np.abs(actual - expected)):.8g} "
                f"mean_abs={np.mean(np.abs(actual - expected)):.8g}"
            )
        except ImportError:
            pass


if __name__ == "__main__":
    main()
