"""Export a speed-only dual-camera Tiny HPT + History8 model to ONNX.

No trained Tiny History8 checkpoint currently exists.  The model keeps the
deployed PingTi schema and FM action head while replacing the visual encoders
and HPT representation with the repository's Tiny dimensions.  Random weights
make the artifacts suitable for latency and conversion validation only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.algo.hpt import HPT
from egomimic.models.denoising_nets import CrossTransformer
from egomimic.models.fm_policy import FMPolicy
from egomimic.models.hpt_nets import MLPPolicyStem, TinyConvImageEncoder
from egomimic.pl_utils.pl_model import ModelWrapper
from egomimic.scripts.export_hpt_resnet_onnx import CameraEncoderForExport
from egomimic.scripts.export_hpt_transformer_onnx import (
    EMBODIMENT,
    FlowStepForExport,
    HPTFeaturesForExport,
    HPTTokensForExport,
    HPTTokensFullHistoryNoMaskForExport,
    HPTTrunkForExport,
    export_and_validate,
)


def cross_attn_specs(embed_dim: int) -> OmegaConf:
    return OmegaConf.create(
        {
            "random_horizon_masking": False,
            "cross_attn": {
                "crossattn_latent": 4,
                "crossattn_heads": 2,
                "crossattn_dim_head": 32,
                "crossattn_modality_dropout": 0.0,
                "modality_embed_dim": embed_dim,
            },
        }
    )


def stem(input_dim: int, embed_dim: int) -> MLPPolicyStem:
    return MLPPolicyStem(
        input_dim=input_dim,
        output_dim=embed_dim,
        widths=[embed_dim],
        specs=cross_attn_specs(embed_dim),
    )


def build_tiny_history8(
    schema_checkpoint: Path,
    *,
    fm_steps: int,
) -> HPT:
    schema_wrapper = ModelWrapper.load_from_checkpoint(
        str(schema_checkpoint),
        weights_only=False,
        map_location="cpu",
    )
    data_schematic = schema_wrapper.model.data_schematic
    del schema_wrapper

    embed_dim = 64
    action_horizon = 100
    condition_horizon = 64
    model = HPT(
        data_schematic=data_schematic,
        camera_transforms={},
        train_image_augs=torch.nn.Identity(),
        eval_image_augs=torch.nn.Identity(),
        trunk={
            "embed_dim": embed_dim,
            "num_blocks": 2,
            "num_heads": 4,
            "token_postprocessing": "action_token",
            "observation_horizon": 8,
            "action_horizon": condition_horizon,
            "no_trunk": False,
            "use_domain_embedding": True,
            "drop_path": 0.0,
            "weight_init_style": "pytorch",
            "temporal_memory": {
                "enabled": True,
                "history_horizon": 8,
                "history_stride": 1,
                "num_memory_tokens": 16,
                "num_layers": 2,
                "num_heads": 4,
                "dim_head": 16,
                "dropout": 0.0,
                "mlp_ratio": 4,
                "max_modalities": 8,
                "temporal_modalities": ["front_img_1", "front_img_2"],
                "memory_only_modalities": [],
            },
        },
        stem_specs={
            EMBODIMENT: {
                "state_joint_pos": stem(6, embed_dim),
                "state_joint_load": stem(6, embed_dim),
            }
        },
        shared_stem_specs={
            "front_img_1": stem(embed_dim, embed_dim),
            "front_img_2": stem(embed_dim, embed_dim),
        },
        head_specs={
            EMBODIMENT: FMPolicy(
                model=CrossTransformer(
                    nblocks=6,
                    cond_dim=embed_dim,
                    hidden_dim=128,
                    act_dim=6,
                    act_seq=action_horizon,
                    n_heads=4,
                    dropout=0.0,
                    mlp_layers=4,
                    mlp_ratio=4,
                ),
                action_horizon=action_horizon,
                infer_ac_dims={EMBODIMENT: 6},
                num_inference_steps=fm_steps,
                pooling=None,
                time_dist="beta",
            )
        },
        shared_obs_keys=["front_img_1", "front_img_2"],
        encoder_specs={
            "front_img_1": TinyConvImageEncoder(output_dim=embed_dim),
            "front_img_2": TinyConvImageEncoder(output_dim=embed_dim),
        },
        domains=[EMBODIMENT],
        pretrained=False,
        pretrained_checkpoint="",
        diffusion=True,
        **{
            "6dof": False,
            "ac_keys": {EMBODIMENT: "actions_joint_query_delta"},
            "reverse_kl_samples": 0,
            "device": torch.device("cpu"),
        },
    )
    model.nets.eval()
    model.device = torch.device("cpu")
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--fm-steps", type=int, default=10)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    if args.fm_steps < 1:
        raise ValueError("--fm-steps must be positive")

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(20260828)
    model = build_tiny_history8(
        Path(args.schema_checkpoint).expanduser(),
        fm_steps=args.fm_steps,
    )
    policy = model.nets["policy"]
    head = policy.heads[EMBODIMENT]
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = torch.rand(1, 3, args.height, args.width, dtype=torch.float32)
    camera_features = {}
    for index, camera_key in enumerate(("front_img_1", "front_img_2"), start=1):
        module = CameraEncoderForExport(policy.encoders[camera_key]).eval()
        reference, _ = export_and_validate(
            module,
            (image,),
            ["image"],
            output_dir / f"{camera_key}_{args.width}x{args.height}.onnx",
            args.opset,
        )
        camera_features[camera_key] = reference
        np.save(output_dir / f"front_img_{index}_reference.npy", reference.numpy())
    np.save(output_dir / "input.npy", image.numpy())

    history = 8
    camera_1 = camera_features["front_img_1"].reshape(
        1, 1, 1, *camera_features["front_img_1"].shape[1:]
    ).repeat(1, history, 1, 1, 1)
    camera_2 = camera_features["front_img_2"].reshape(
        1, 1, 1, *camera_features["front_img_2"].shape[1:]
    ).repeat(1, history, 1, 1, 1)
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

    token_module = HPTTokensForExport(policy).eval()
    feature_module = HPTFeaturesForExport(policy).eval()
    with torch.inference_mode():
        tokens = token_module(*feature_inputs).detach()
        condition = feature_module(*feature_inputs).detach()

    no_mask_module = HPTTokensFullHistoryNoMaskForExport(policy).eval()
    no_mask_inputs = (camera_1, camera_2, joint_pos, joint_load)
    no_mask_names = ["front_img_1", "front_img_2", "joint_pos", "joint_load"]
    no_mask_reference, _ = export_and_validate(
        no_mask_module,
        no_mask_inputs,
        no_mask_names,
        output_dir / "hpt_history8_tokens_no_mask.onnx",
        args.opset,
    )
    np.savez(
        output_dir / "hpt_history8_tokens_no_mask_inputs.npz",
        **{
            name: value.numpy()
            for name, value in zip(no_mask_names, no_mask_inputs)
        },
        output=no_mask_reference.numpy(),
    )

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

    action_dim = 6
    noisy_action = torch.randn((1, 100, action_dim), dtype=torch.float32)
    timestep = torch.full((1,), 0.5, dtype=torch.float32)
    flow_module = FlowStepForExport(head.model).eval()
    flow_reference, _ = export_and_validate(
        flow_module,
        (noisy_action, timestep, condition),
        ["noisy_action", "timestep", "condition"],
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
    with torch.inference_mode():
        for integration_steps in (5, 10):
            action = noisy_action.clone()
            integration_time = torch.ones((1,), dtype=torch.float32)
            dt = -1.0 / integration_steps
            for _ in range(integration_steps):
                velocity = flow_module(action, integration_time, condition)
                action = action + dt * velocity
                integration_time = integration_time + dt
            action.numpy().astype(np.float32).tofile(
                output_dir / f"hpt_flow_action_reference_steps{integration_steps}.bin"
            )

    metadata = {
        "trained": False,
        "purpose": "latency-only",
        "schema_checkpoint": str(Path(args.schema_checkpoint).expanduser()),
        "model_parameters": sum(p.numel() for p in model.nets.parameters()),
        "embed_dim": 64,
        "hpt_blocks": 2,
        "hpt_heads": 4,
        "history_horizon": 8,
        "memory_tokens": 16,
        "camera_feature_shape": list(camera_features["front_img_1"].shape),
        "tokens_shape": list(tokens.shape),
        "condition_shape": list(condition.shape),
        "action_shape": [1, 100, 6],
        "fm_steps": args.fm_steps,
        "fm_architecture": "unchanged Base CrossTransformer 6x128",
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
