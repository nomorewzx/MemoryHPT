"""Benchmark a dual-camera History-8 HPT checkpoint on an ARM CPU.

The steady-state rollout path encodes only the newest frame from each camera,
keeps the last eight encoded observations, and runs the HPT/FM policy over that
feature history.  This script mirrors that path with deterministic synthetic
480x640 RGB inputs, so camera and robot I/O are intentionally excluded.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from egomimic.pl_utils.pl_model import ModelWrapper
from egomimic.rldb.embodiment.embodiment import get_embodiment_id


EMBODIMENT = "so100_singlearm"
RAW_ACTION_KEY = "actions_joint_query_delta"
RAW_JOINT_POS_KEY = "observations.state.joint_pos"
RAW_JOINT_LOAD_KEY = "observations.state.joint_load"


class RKNNHPTTrunk(torch.nn.Module):
    """Drop-in replacement for HPT's SimpleTransformer inference interface."""

    def __init__(self, runtime) -> None:
        super().__init__()
        object.__setattr__(self, "_runtime", runtime)

    def forward(self, tokens, *args, **kwargs):
        value = np.ascontiguousarray(tokens.detach().cpu().numpy())
        output = self._runtime.inference(inputs=[value])[0]
        output = torch.from_numpy(np.asarray(output).reshape(1, 64, 256))
        return output, []


class RKNNFlowStep(torch.nn.Module):
    """Drop-in replacement for one CrossTransformer velocity evaluation."""

    def __init__(self, runtime) -> None:
        super().__init__()
        object.__setattr__(self, "_runtime", runtime)

    def forward(self, noisy_action, timestep, condition, *args, **kwargs):
        inputs = [
            np.ascontiguousarray(value.detach().cpu().numpy())
            for value in (noisy_action, timestep, condition)
        ]
        output = self._runtime.inference(inputs=inputs)[0]
        return torch.from_numpy(np.asarray(output).reshape(noisy_action.shape))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--inference-steps", type=int, default=None)
    parser.add_argument("--dynamic-int8", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument(
        "--camera-updates-per-query", type=int, choices=(1, 2), default=2
    )
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--json-out", default=None)
    parser.add_argument(
        "--rknn-dir",
        default=None,
        help="Use two RKNN camera encoders from this directory.",
    )
    parser.add_argument(
        "--rknn-transformer-dir",
        default=None,
        help="Replace the 16-layer HPT trunk and FM velocity model with RKNN.",
    )
    parser.add_argument(
        "--rknn-all-transformer-steady-state",
        action="store_true",
        help=(
            "Also run all-valid History-8 stems/TemporalMemory on RKNN. "
            "This path rejects padded startup histories."
        ),
    )
    return parser.parse_args()


def rss_kib() -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def latency_stats_ms(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)

    def percentile(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = q * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {
        "mean": statistics.fmean(samples),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "min": ordered[0],
        "max": ordered[-1],
    }


def measure(fn, warmup: int, iters: int) -> tuple[dict[str, float], object]:
    result = None
    for _ in range(warmup):
        result = fn()
    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return latency_stats_ms(samples), result


def main() -> None:
    args = parse_args()
    if args.rknn_all_transformer_steady_state and not args.rknn_transformer_dir:
        raise ValueError(
            "--rknn-all-transformer-steady-state requires --rknn-transformer-dir"
        )
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)

    checkpoint = str(Path(args.checkpoint).expanduser())
    load_started = time.perf_counter()
    wrapper = ModelWrapper.load_from_checkpoint(
        checkpoint, weights_only=False, map_location="cpu"
    )
    wrapper.eval()
    wrapper.model.device = torch.device("cpu")
    model_parameters = sum(p.numel() for p in wrapper.parameters())
    model_load_s = time.perf_counter() - load_started

    if args.channels_last:
        # Module.to(memory_format=...) also visits Linear weights and rejects
        # their rank. Convert only convolution kernels; the encoder input is
        # converted separately below.
        for module in wrapper.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.weight.data = module.weight.data.contiguous(
                    memory_format=torch.channels_last
                )

    policy = wrapper.model.nets["policy"]
    head = policy.heads[EMBODIMENT]
    original_inference_steps = int(head.num_inference_steps)
    if args.inference_steps is not None:
        if args.inference_steps < 1:
            raise ValueError("--inference-steps must be positive")
        head.num_inference_steps = int(args.inference_steps)

    quantization_engine = torch.backends.quantized.engine
    if args.dynamic_int8:
        # Dynamic quantization targets the many Linear layers in the HPT trunk,
        # temporal memory, and flow-matching head. Convolutional image encoders
        # remain FP32 because post-training calibration data is not available.
        if "qnnpack" in torch.backends.quantized.supported_engines:
            torch.backends.quantized.engine = "qnnpack"
        wrapper = torch.ao.quantization.quantize_dynamic(
            wrapper, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
        )
        wrapper.eval()
        wrapper.model.device = torch.device("cpu")
        policy = wrapper.model.nets["policy"]
        head = policy.heads[EMBODIMENT]
        quantization_engine = torch.backends.quantized.engine

    embodiment_id = get_embodiment_id(EMBODIMENT)
    history_horizon = int(policy.temporal_memory.history_horizon)
    action_horizon = int(head.action_horizon)
    action_dim = int(head.infer_ac_dims[EMBODIMENT])
    camera_keys = list(wrapper.model.camera_keys[embodiment_id])

    image = torch.rand(
        1, 3, args.image_height, args.image_width, dtype=torch.float32
    )
    if wrapper.model.eval_image_augs:
        image = wrapper.model.eval_image_augs(image)
    if args.channels_last:
        image = image.contiguous(memory_format=torch.channels_last)

    rknn_runtimes = {}
    transformer_runtimes = {}
    rknn_executor = None
    rknn_image = None
    if args.rknn_dir:
        from rknnlite.api import RKNNLite

        rknn_root = Path(args.rknn_dir).expanduser()
        core_masks = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1]
        for camera_key, core_mask in zip(camera_keys, core_masks):
            model_path = (
                rknn_root
                / f"{camera_key}_{args.image_width}x{args.image_height}_fp16.rknn"
            )
            runtime = RKNNLite(verbose=False)
            status = runtime.load_rknn(str(model_path))
            if status != 0:
                raise RuntimeError(f"load_rknn({model_path}) failed: {status}")
            status = runtime.init_runtime(core_mask=core_mask)
            if status != 0:
                raise RuntimeError(f"init_runtime({model_path}) failed: {status}")
            rknn_runtimes[camera_key] = runtime
        rknn_executor = ThreadPoolExecutor(max_workers=len(rknn_runtimes))
        rknn_image = image.numpy().transpose(0, 2, 3, 1).copy()

    if args.rknn_transformer_dir:
        from rknnlite.api import RKNNLite

        transformer_root = Path(args.rknn_transformer_dir).expanduser()
        transformer_models = [
            ("trunk", "hpt_trunk_fp16.rknn"),
            ("flow_step", "hpt_flow_step_fp16.rknn"),
        ]
        if args.rknn_all_transformer_steady_state:
            transformer_models.append(
                ("tokens_no_mask", "hpt_history8_tokens_no_mask_fp16.rknn")
            )
        for name, filename in transformer_models:
            runtime = RKNNLite(verbose=False)
            model_path = transformer_root / filename
            status = runtime.load_rknn(str(model_path))
            if status != 0:
                raise RuntimeError(f"load_rknn({model_path}) failed: {status}")
            status = runtime.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
            if status != 0:
                raise RuntimeError(f"init_runtime({model_path}) failed: {status}")
            transformer_runtimes[name] = runtime

    joint_pos = torch.tensor(
        [[-13.0, -33.0, 68.0, -6.0, 55.0, 22.0]], dtype=torch.float32
    )
    joint_load = torch.zeros((1, action_dim), dtype=torch.float32)
    dummy_actions = torch.zeros(
        (1, action_horizon, action_dim), dtype=torch.float32
    )
    dummy_actions[:, :, -1] = joint_pos[:, -1:].expand(-1, action_horizon)
    history_mask = torch.ones((1, history_horizon), dtype=torch.bool)

    def make_raw_batch() -> dict[str, dict[str, torch.Tensor]]:
        return {
            EMBODIMENT: {
                RAW_JOINT_POS_KEY: joint_pos,
                RAW_JOINT_LOAD_KEY: joint_load,
                RAW_ACTION_KEY: dummy_actions,
                "history_pad_mask": history_mask,
            }
        }

    def encode_pytorch_cameras(keys: list[str]) -> dict[str, torch.Tensor]:
        encoded = {}
        encoder_input = image.unsqueeze(1).unsqueeze(1)
        for camera_key in keys:
            encoded[camera_key] = policy.encoders[camera_key](encoder_input)
        return encoded

    def encode_cameras(keys: list[str]) -> dict[str, torch.Tensor]:
        if rknn_runtimes:
            def run_one(camera_key: str) -> torch.Tensor:
                value = rknn_runtimes[camera_key].inference(
                    inputs=[rknn_image], data_format=["nhwc"]
                )[0]
                return torch.from_numpy(value).reshape(1, 1, 1, -1, 256)

            if len(keys) > 1:
                futures = {
                    key: rknn_executor.submit(run_one, key) for key in keys
                }
                return {key: future.result() for key, future in futures.items()}
            return {keys[0]: run_one(keys[0])}
        return encode_pytorch_cameras(keys)

    updated_camera_keys = camera_keys[: args.camera_updates_per_query]

    def encode_new_frames() -> dict[str, torch.Tensor]:
        return encode_cameras(updated_camera_keys)

    with torch.inference_mode():
        one_frame = encode_cameras(camera_keys)
        history_base = {
            key: value.repeat(1, history_horizon, 1, 1, 1)
            for key, value in one_frame.items()
        }
        processed = wrapper.model.process_batch_for_training(make_raw_batch())
        transformer_validation = None
        if transformer_runtimes:
            torch.manual_seed(24680)
            cpu_transformer_prediction = wrapper.model.forward_eval(
                processed,
                encoded_camera_features={embodiment_id: history_base},
            )[f"{EMBODIMENT}_{RAW_ACTION_KEY}"].detach().float()
            if args.rknn_all_transformer_steady_state:
                def rknn_forward_features(policy_self, domain, data):
                    history_mask_value = data.get("history_pad_mask")
                    if history_mask_value is None or not bool(
                        torch.all(history_mask_value).item()
                    ):
                        raise ValueError(
                            "All-NPU steady-state path requires eight valid history frames"
                        )
                    token_inputs = [
                        np.ascontiguousarray(data[key].detach().cpu().numpy())
                        for key in (
                            "front_img_1",
                            "front_img_2",
                            "state_joint_pos",
                            "state_joint_load",
                        )
                    ]
                    token_value = transformer_runtimes[
                        "tokens_no_mask"
                    ].inference(inputs=token_inputs)[0]
                    token_value = np.ascontiguousarray(
                        np.asarray(token_value).reshape(1, 144, 256)
                    )
                    feature_value = transformer_runtimes["trunk"].inference(
                        inputs=[token_value]
                    )[0]
                    features = torch.from_numpy(
                        np.asarray(feature_value).reshape(1, 64, 256)
                    )
                    return features, []

                policy.forward_features = types.MethodType(
                    rknn_forward_features, policy
                )
            else:
                policy.trunk["trunk"] = RKNNHPTTrunk(
                    transformer_runtimes["trunk"]
                )
            head.model = RKNNFlowStep(transformer_runtimes["flow_step"])
            torch.manual_seed(24680)
            npu_transformer_prediction = wrapper.model.forward_eval(
                processed,
                encoded_camera_features={embodiment_id: history_base},
            )[f"{EMBODIMENT}_{RAW_ACTION_KEY}"].detach().float()
            delta = npu_transformer_prediction - cpu_transformer_prediction
            transformer_validation = {
                "note": "same encoded history and identical FM noise",
                "action_mean_abs": float(delta.abs().mean()),
                "action_max_abs": float(delta.abs().max()),
                "action_rmse": float(torch.sqrt(torch.mean(delta.square()))),
                "cpu_action_std": float(cpu_transformer_prediction.std()),
                "npu_action_std": float(npu_transformer_prediction.std()),
            }
        hybrid_validation = None
        if rknn_runtimes:
            pytorch_one_frame = encode_pytorch_cameras(camera_keys)
            pytorch_history = {
                key: value.repeat(1, history_horizon, 1, 1, 1)
                for key, value in pytorch_one_frame.items()
            }
            torch.manual_seed(12345)
            pytorch_prediction = wrapper.model.forward_eval(
                processed,
                encoded_camera_features={embodiment_id: pytorch_history},
            )[f"{EMBODIMENT}_{RAW_ACTION_KEY}"].detach().float()
            torch.manual_seed(12345)
            rknn_prediction = wrapper.model.forward_eval(
                processed,
                encoded_camera_features={embodiment_id: history_base},
            )[f"{EMBODIMENT}_{RAW_ACTION_KEY}"].detach().float()
            delta = rknn_prediction - pytorch_prediction
            hybrid_validation = {
                "note": "synthetic image, identical FM noise",
                "action_mean_abs": float(delta.abs().mean()),
                "action_max_abs": float(delta.abs().max()),
                "action_rmse": float(torch.sqrt(torch.mean(delta.square()))),
                "pytorch_action_std": float(pytorch_prediction.std()),
                "rknn_action_std": float(rknn_prediction.std()),
            }

        def policy_only():
            return wrapper.model.forward_eval(
                processed,
                encoded_camera_features={embodiment_id: history_base},
            )

        def end_to_end_query():
            newest = encode_new_frames()
            history = {
                key: (
                    torch.cat((history_base[key][:, 1:], newest[key]), dim=1)
                    if key in newest
                    else history_base[key]
                )
                for key in camera_keys
            }
            batch = wrapper.model.process_batch_for_training(make_raw_batch())
            return wrapper.model.forward_eval(
                batch, encoded_camera_features={embodiment_id: history}
            )

        encode_stats, _ = measure(encode_new_frames, args.warmup, args.iters)
        policy_stats, policy_result = measure(policy_only, args.warmup, args.iters)
        e2e_stats, e2e_result = measure(end_to_end_query, args.warmup, args.iters)

    prediction_key = f"{EMBODIMENT}_{RAW_ACTION_KEY}"
    output = e2e_result[prediction_key].detach().float()
    report = {
        "checkpoint": checkpoint,
        "platform": {
            "machine": os.uname().machine,
            "torch": torch.__version__,
            "threads": args.threads,
            "interop_threads": 1,
            "quantization_engine": quantization_engine,
        },
        "model": {
            "parameters": model_parameters,
            "history_horizon": history_horizon,
            "camera_keys": camera_keys,
            "image_shape": [1, 3, args.image_height, args.image_width],
            "action_shape": [1, action_horizon, action_dim],
            "original_inference_steps": original_inference_steps,
            "inference_steps": int(head.num_inference_steps),
            "dynamic_int8": bool(args.dynamic_int8),
            "channels_last": bool(args.channels_last),
            "camera_updates_per_query": args.camera_updates_per_query,
            "camera_encoder_backend": "rknn_fp16" if args.rknn_dir else "pytorch_fp32",
            "hpt_trunk_backend": (
                "rknn_fp16" if args.rknn_transformer_dir else "pytorch_fp32"
            ),
            "flow_step_backend": (
                "rknn_fp16" if args.rknn_transformer_dir else "pytorch_fp32"
            ),
            "temporal_memory_backend": (
                "rknn_fp16_all_valid_no_mask"
                if args.rknn_all_transformer_steady_state
                else "pytorch_fp32"
            ),
        },
        "resource": {
            "model_load_s": model_load_s,
            "rss_kib": rss_kib(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
        "latency_ms": {
            "encode_new_camera_frames": encode_stats,
            "policy_from_cached_history": policy_stats,
            "steady_state_sync_query": e2e_stats,
        },
        "derived": {
            "sync_query_hz_p50": 1000.0 / e2e_stats["p50"],
            "policy_hz_p50": 1000.0 / policy_stats["p50"],
        },
        "output": {
            "shape": list(output.shape),
            "finite": bool(torch.isfinite(output).all()),
            "mean": float(output.mean()),
            "std": float(output.std()),
            "l2": float(torch.linalg.vector_norm(output)),
        },
        "hybrid_validation": hybrid_validation,
        "transformer_validation": transformer_validation,
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        output_path = Path(args.json_out).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n")
    if rknn_executor is not None:
        rknn_executor.shutdown(wait=True)
    for runtime in rknn_runtimes.values():
        runtime.release()
    for runtime in transformer_runtimes.values():
        runtime.release()


if __name__ == "__main__":
    main()
