"""Export the non-visual History-8 HPT graphs to static ONNX models.

The camera encoders are exported separately.  This script starts at their
300x256 feature maps and exports (1) the temporal-memory plus HPT trunk and
(2) one velocity-evaluation step of the flow-matching action head.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from egomimic.pl_utils.pl_model import ModelWrapper


EMBODIMENT = "so100_singlearm"


class HPTFeaturesForExport(torch.nn.Module):
    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        front_img_1: torch.Tensor,
        front_img_2: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_load: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        data = {
            "front_img_1": front_img_1,
            "front_img_2": front_img_2,
            "state_joint_pos": joint_pos,
            "state_joint_load": joint_load,
            "history_pad_mask": history_mask,
            "_encoded_modalities": ("front_img_1", "front_img_2"),
        }
        return self.policy.forward_features(EMBODIMENT, data)[0]


class HPTTokensForExport(torch.nn.Module):
    """Export stems and temporal memory, stopping before the 16-layer trunk."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        front_img_1: torch.Tensor,
        front_img_2: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_load: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        data = {
            "front_img_1": front_img_1,
            "front_img_2": front_img_2,
            "state_joint_pos": joint_pos,
            "state_joint_load": joint_load,
            "history_pad_mask": history_mask,
            "_encoded_modalities": ("front_img_1", "front_img_2"),
        }
        data = self.policy.preprocess_states(EMBODIMENT, data)
        stem_tokens, _ = self.policy.stem_process(EMBODIMENT, data)
        return self.policy.preprocess_tokens(EMBODIMENT, stem_tokens)


class IgnoreCrossAttentionMask(torch.nn.Module):
    """Use the same attention weights while omitting an all-valid mask."""

    def __init__(self, attention: torch.nn.Module) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, x, context, mask=None):
        return self.attention(x, context, mask=None)


class HPTTokensFullHistoryNoMaskForExport(torch.nn.Module):
    """Steady-state tokenization with all eight history frames valid."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        policy = copy.deepcopy(policy)
        for layer in policy.temporal_memory.layers:
            layer.cross_attn = IgnoreCrossAttentionMask(layer.cross_attn)
        self.tokens = HPTTokensForExport(policy)

    def forward(self, front_img_1, front_img_2, joint_pos, joint_load):
        history_mask = torch.ones(
            (front_img_1.shape[0], front_img_1.shape[1]),
            dtype=torch.bool,
            device=front_img_1.device,
        )
        return self.tokens(
            front_img_1,
            front_img_2,
            joint_pos,
            joint_load,
            history_mask,
        )


class HPTTrunkForExport(torch.nn.Module):
    """Export only the fixed-shape 16-layer self-attention trunk."""

    def __init__(self, policy: torch.nn.Module) -> None:
        super().__init__()
        self.trunk = policy.trunk["trunk"]
        self.action_horizon = int(policy.action_horizon)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        trunk_tokens, _ = self.trunk(tokens)
        return trunk_tokens[:, : self.action_horizon]


class FlowStepForExport(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(noisy_action, timestep, condition)


def export_and_validate(
    module: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_path: Path,
    opset: int,
) -> tuple[torch.Tensor, float]:
    with torch.inference_mode():
        started = time.perf_counter()
        reference = module(*inputs).detach().cpu()
        cpu_ms = (time.perf_counter() - started) * 1000.0
        torch.onnx.export(
            module,
            inputs,
            str(output_path),
            input_names=input_names,
            output_names=["output"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    print(
        f"exported {output_path.name}: output={tuple(reference.shape)} "
        f"cpu_once_ms={cpu_ms:.3f} size={output_path.stat().st_size}",
        flush=True,
    )
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(output_path), providers=["CPUExecutionProvider"]
        )
        feed = {
            name: value.detach().cpu().numpy()
            for name, value in zip(input_names, inputs)
        }
        actual = session.run(None, feed)[0]
        expected = reference.numpy()
        print(
            f"validated {output_path.name}: "
            f"max_abs={np.max(np.abs(actual - expected)):.8g} "
            f"mean_abs={np.mean(np.abs(actual - expected)):.8g}",
            flush=True,
        )
    except ImportError:
        pass
    return reference, cpu_ms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--opset", type=int, default=17)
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
    args = parser.parse_args()

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    # The inference fast path is an internal PyTorch-only operator
    # (aten::_native_multi_head_attention) and has no ONNX symbolic.  The
    # regular path lowers the same weights/math to portable primitive ops.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(20260828)
    wrapper = ModelWrapper.load_from_checkpoint(
        str(Path(args.checkpoint).expanduser()),
        weights_only=False,
        map_location="cpu",
    )
    wrapper.eval()
    policy = wrapper.model.nets["policy"]
    head = policy.heads[EMBODIMENT]
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    history = int(policy.temporal_memory.history_horizon)
    camera_shape = (1, history, 1, 300, int(policy.embed_dim))
    camera_1 = torch.randn(camera_shape, dtype=torch.float32)
    camera_2 = torch.randn(camera_shape, dtype=torch.float32)
    joint_pos = torch.randn((1, 1, 6), dtype=torch.float32)
    joint_load = torch.randn((1, 1, 6), dtype=torch.float32)
    history_mask = torch.ones((1, history), dtype=torch.bool)

    feature_inputs = (camera_1, camera_2, joint_pos, joint_load, history_mask)
    feature_names = [
        "front_img_1",
        "front_img_2",
        "joint_pos",
        "joint_load",
        "history_mask",
    ]
    feature_module = HPTFeaturesForExport(policy).eval()
    token_module = HPTTokensForExport(policy).eval()
    with torch.inference_mode():
        tokens = token_module(*feature_inputs).detach()
        condition = feature_module(*feature_inputs).detach()

    if args.component in ("tokens", "all"):
        token_reference, _ = export_and_validate(
            token_module,
            feature_inputs,
            feature_names,
            output_dir / "hpt_history8_tokens.onnx",
            args.opset,
        )
        np.savez(
            output_dir / "hpt_history8_tokens_inputs.npz",
            **{
                name: value.detach().cpu().numpy()
                for name, value in zip(feature_names, feature_inputs)
            },
            output=token_reference.numpy(),
        )

    if args.component in ("tokens-no-mask", "all"):
        no_mask_module = HPTTokensFullHistoryNoMaskForExport(policy).eval()
        no_mask_inputs = (camera_1, camera_2, joint_pos, joint_load)
        no_mask_names = [
            "front_img_1",
            "front_img_2",
            "joint_pos",
            "joint_load",
        ]
        no_mask_reference, _ = export_and_validate(
            no_mask_module,
            no_mask_inputs,
            no_mask_names,
            output_dir / "hpt_history8_tokens_no_mask.onnx",
            args.opset,
        )
        print(
            "all-valid mask equivalence: "
            f"max_abs={(no_mask_reference - tokens).abs().max().item():.8g} "
            f"mean_abs={(no_mask_reference - tokens).abs().mean().item():.8g}",
            flush=True,
        )
        np.savez(
            output_dir / "hpt_history8_tokens_no_mask_inputs.npz",
            **{
                name: value.detach().cpu().numpy()
                for name, value in zip(no_mask_names, no_mask_inputs)
            },
            output=no_mask_reference.numpy(),
        )

    if args.component in ("trunk", "all"):
        trunk_module = HPTTrunkForExport(policy).eval()
        trunk_reference, _ = export_and_validate(
            trunk_module,
            (tokens,),
            ["tokens"],
            output_dir / "hpt_trunk.onnx",
            args.opset,
        )
        np.savez(
            output_dir / "hpt_trunk_inputs.npz",
            tokens=tokens.numpy(),
            output=trunk_reference.numpy(),
        )

    if args.component in ("features", "all"):
        export_and_validate(
            feature_module,
            feature_inputs,
            feature_names,
            output_dir / "hpt_history8_features.onnx",
            args.opset,
        )
        np.savez(
            output_dir / "hpt_history8_features_inputs.npz",
            **{
                name: value.detach().cpu().numpy()
                for name, value in zip(feature_names, feature_inputs)
            },
            output=condition.detach().cpu().numpy(),
        )

    if args.component in ("flow-step", "all"):
        action_dim = int(head.infer_ac_dims[EMBODIMENT])
        noisy_action = torch.randn(
            (1, int(head.action_horizon), action_dim), dtype=torch.float32
        )
        timestep = torch.full((1,), 0.5, dtype=torch.float32)
        flow_inputs = (noisy_action, timestep, condition)
        flow_names = ["noisy_action", "timestep", "condition"]
        flow_module = FlowStepForExport(head.model).eval()
        flow_reference, _ = export_and_validate(
            flow_module,
            flow_inputs,
            flow_names,
            output_dir / "hpt_flow_step.onnx",
            args.opset,
        )
        np.savez(
            output_dir / "hpt_flow_step_inputs.npz",
            noisy_action=noisy_action.numpy(),
            timestep=timestep.numpy(),
            condition=condition.numpy(),
            output=flow_reference.numpy(),
        )


if __name__ == "__main__":
    main()
