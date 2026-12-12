"""Benchmark current-only and temporal-history HPT inference.

The benchmark uses randomly initialized models and synthetic observations.  It
separates the work performed by the SO100 rollout into three useful timings:

1. current-only query, including both camera encoders;
2. one History16 observation-record operation (both camera encoders);
3. History16 query using cached camera features.

No checkpoint, dataset, robot, or training process is touched.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import hydra
import torch
from omegaconf import open_dict

from egomimic.utils.hydra_utils import load_config


MODEL_CONFIGS = {
    "base": {
        "current": "model/hpt_bc_so100_singlearm_joint_load_dual_camera_base",
        "history": (
            "model/"
            "hpt_bc_so100_singlearm_joint_load_dual_camera_history16_base"
        ),
    },
    "64block": {
        "current": (
            "model/"
            "hpt_bc_so100_singlearm_joint_load_dual_camera_64block"
        ),
        "history": (
            "model/"
            "hpt_bc_so100_singlearm_joint_load_dual_camera_history16_64block"
        ),
    },
}

SCHEMATIC_CONFIGS = {
    "current": "data_schematic/so100_singlearm_joint_load_dual_camera",
    "history": (
        "data_schematic/so100_singlearm_joint_load_dual_camera_history16"
    ),
}


@dataclass
class Timing:
    mean_ms: float
    median_ms: float
    p95_ms: float
    minimum_ms: float
    maximum_ms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=tuple(MODEL_CONFIGS),
        default=["base", "64block"],
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--frequency", type=float, default=30.0)
    parser.add_argument("--query-frequency", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def synchronization(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, int(len(ordered) * fraction + 0.5) - 1))
    return ordered[position]


def measure(
    fn,
    *,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> Timing:
    for _ in range(warmup):
        fn()
    synchronization(device)

    samples = []
    for _ in range(iterations):
        synchronization(device)
        start = time.perf_counter()
        fn()
        synchronization(device)
        samples.append((time.perf_counter() - start) * 1000.0)

    return Timing(
        mean_ms=statistics.fmean(samples),
        median_ms=statistics.median(samples),
        p95_ms=percentile(samples, 0.95),
        minimum_ms=min(samples),
        maximum_ms=max(samples),
    )


def instantiate_model(
    config_name: str,
    schematic_name: str,
    device: torch.device,
):
    model_cfg = load_config(config_name)
    schematic_cfg = load_config(schematic_name)

    # Avoid downloads and guarantee that this is a random-init benchmark.
    with open_dict(model_cfg):
        for encoder_cfg in model_cfg.robomimic_model.encoder_specs.values():
            encoder_cfg.weights = None

    schematic = hydra.utils.instantiate(schematic_cfg)
    algo = hydra.utils.instantiate(
        model_cfg.robomimic_model,
        data_schematic=schematic,
        viz_func={},
        device=device,
    )
    algo.nets.eval()
    return algo


def random_images(
    *,
    batch_size: int,
    horizon: int,
    height: int,
    width: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    shape = (batch_size, horizon, 1, 3, height, width)
    return {
        "front_img_1": torch.rand(shape, device=device),
        "front_img_2": torch.rand(shape, device=device),
    }


def base_data(
    *,
    batch_size: int,
    horizon: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        "state_joint_pos": torch.randn(
            batch_size, horizon, 6, device=device
        ),
        "state_joint_load": torch.randn(
            batch_size, horizon, 6, device=device
        ),
    }


def encode_camera_pair(
    policy,
    images: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key: policy.encoders[key](value)
        for key, value in images.items()
    }


def fill_history_cache(
    policy,
    frame_images: dict[str, torch.Tensor],
    history_horizon: int,
) -> dict[str, torch.Tensor]:
    frames = {key: [] for key in frame_images}
    for _ in range(history_horizon):
        encoded = encode_camera_pair(policy, frame_images)
        for key, value in encoded.items():
            frames[key].append(value.detach())
    return {key: torch.cat(values, dim=1) for key, values in frames.items()}


def model_parameter_count(algo) -> int:
    return sum(parameter.numel() for parameter in algo.nets.parameters())


def benchmark_variant(
    variant: str,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    batch_size = 1
    history_horizon = 16

    current_algo = instantiate_model(
        MODEL_CONFIGS[variant]["current"],
        SCHEMATIC_CONFIGS["current"],
        device,
    )
    current_policy = current_algo.nets["policy"]
    current_images = random_images(
        batch_size=batch_size,
        horizon=1,
        height=args.height,
        width=args.width,
        device=device,
    )
    current_data = {
        **current_images,
        **base_data(
            batch_size=batch_size,
            horizon=1,
            device=device,
        ),
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        def current_query():
            data = dict(current_data)
            with autocast_context(device, dtype):
                return current_policy("so100_singlearm", data)

        current_timing = measure(
            current_query,
            device=device,
            warmup=args.warmup,
            iterations=args.iterations,
        )
    current_peak_mib = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None
    )
    current_params = model_parameter_count(current_algo)

    del current_data, current_images, current_policy, current_algo
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    history_algo = instantiate_model(
        MODEL_CONFIGS[variant]["history"],
        SCHEMATIC_CONFIGS["history"],
        device,
    )
    history_policy = history_algo.nets["policy"]
    frame_images = random_images(
        batch_size=batch_size,
        horizon=1,
        height=args.height,
        width=args.width,
        device=device,
    )

    with torch.inference_mode():
        def record_observation():
            with autocast_context(device, dtype):
                return encode_camera_pair(history_policy, frame_images)

        encoder_timing = measure(
            record_observation,
            device=device,
            warmup=args.warmup,
            iterations=args.iterations,
        )

        with autocast_context(device, dtype):
            encoded_history = fill_history_cache(
                history_policy,
                frame_images,
                history_horizon,
            )

    history_data = {
        **encoded_history,
        **base_data(
            batch_size=batch_size,
            horizon=history_horizon,
            device=device,
        ),
        "history_action_history_actions_joint": torch.randn(
            batch_size, history_horizon, 6, device=device
        ),
        "history_pad_mask": torch.ones(
            batch_size, history_horizon, dtype=torch.bool, device=device
        ),
        "history_action_pad_mask": torch.ones(
            batch_size, history_horizon, dtype=torch.bool, device=device
        ),
        "_encoded_modalities": tuple(encoded_history),
    }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        def history_query():
            data = dict(history_data)
            with autocast_context(device, dtype):
                return history_policy("so100_singlearm", data)

        history_timing = measure(
            history_query,
            device=device,
            warmup=args.warmup,
            iterations=args.iterations,
        )
    history_peak_mib = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None
    )
    history_params = model_parameter_count(history_algo)

    step_budget_ms = 1000.0 / args.frequency
    q = args.query_frequency
    synchronous_mean_per_step_ms = (
        encoder_timing.mean_ms + history_timing.mean_ms / q
    )
    current_amortized_mean_per_step_ms = current_timing.mean_ms / q

    result = {
        "variant": variant,
        "device": str(device),
        "dtype": str(dtype).removeprefix("torch."),
        "image_shape": [batch_size, 3, args.height, args.width],
        "history_horizon": history_horizon,
        "frequency_hz": args.frequency,
        "query_frequency_steps": q,
        "step_budget_ms": step_budget_ms,
        "current": {
            "parameter_count": current_params,
            "query_including_two_encoders": asdict(current_timing),
            "amortized_mean_per_control_step_ms": (
                current_amortized_mean_per_step_ms
            ),
            "peak_allocated_mib": current_peak_mib,
        },
        "history": {
            "parameter_count": history_params,
            "two_camera_encode_per_observation": asdict(encoder_timing),
            "cached_query": asdict(history_timing),
            "synchronous_amortized_mean_per_control_step_ms": (
                synchronous_mean_per_step_ms
            ),
            "encoder_fits_step_budget_by_mean": (
                encoder_timing.mean_ms < step_budget_ms
            ),
            "peak_allocated_mib": history_peak_mib,
        },
        "ratios": {
            "cached_history_query_over_current_full_query": (
                history_timing.mean_ms / current_timing.mean_ms
            ),
            "synchronous_history_over_current_amortized": (
                synchronous_mean_per_step_ms
                / current_amortized_mean_per_step_ms
            ),
        },
    }

    del history_data, encoded_history, frame_images
    del history_policy, history_algo
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def print_result(result: dict) -> None:
    current = result["current"]
    history = result["history"]
    ratios = result["ratios"]
    print(f"\n[{result['variant']}] {result['device']} {result['dtype']}")
    print(
        "  current full query:       "
        f"{current['query_including_two_encoders']['mean_ms']:.2f} ms mean, "
        f"{current['query_including_two_encoders']['p95_ms']:.2f} ms p95"
    )
    print(
        "  history 2-camera encode:  "
        f"{history['two_camera_encode_per_observation']['mean_ms']:.2f} ms "
        "per control step"
    )
    print(
        "  history cached query:     "
        f"{history['cached_query']['mean_ms']:.2f} ms mean, "
        f"{history['cached_query']['p95_ms']:.2f} ms p95"
    )
    print(
        "  amortized current/history:"
        f" {current['amortized_mean_per_control_step_ms']:.2f} / "
        f"{history['synchronous_amortized_mean_per_control_step_ms']:.2f} "
        "ms per control step"
    )
    print(
        "  ratios cached-query/sync-total: "
        f"{ratios['cached_history_query_over_current_full_query']:.2f}x / "
        f"{ratios['synchronous_history_over_current_amortized']:.2f}x"
    )
    print(
        "  encoder within control-step budget: "
        f"{history['encoder_fits_step_budget_by_mean']} "
        f"({result['step_budget_ms']:.2f} ms budget)"
    )
    if current["peak_allocated_mib"] is not None:
        print(
            "  peak allocated current/history: "
            f"{current['peak_allocated_mib']:.0f} / "
            f"{history['peak_allocated_mib']:.0f} MiB"
        )


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("--warmup must be >= 0 and --iterations must be >= 1")
    if args.frequency <= 0 or args.query_frequency < 1:
        raise ValueError("frequency and query frequency must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    results = [
        benchmark_variant(variant, args, device, dtype)
        for variant in args.variants
    ]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            print_result(result)


if __name__ == "__main__":
    main()
