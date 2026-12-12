#!/usr/bin/env python3
"""Measure the frozen-ResNet visual path used by History-8 HPT training.

This isolates the expensive part that otherwise hides behind the Lightning
step timer.  Run it on the same GPU node and with the same ``lerobot_py312``
environment before/after switching to the cached-feature config::

    python -m egomimic.scripts.benchmark_hpt_visual_path --device cuda

The benchmark measures a forward plus projection backward pass for raw RGB
images and for cached ResNet18 layer4 features.  It does not claim that the
cached path preserves image augmentation; the training cache intentionally
uses the no-augmentation setup from the optimized config.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext

import torch

from egomimic.models.hpt_nets import ResNet
from egomimic.models.precomputed_visual_features import CachedResNet18Encoder


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _measure(module, inputs, *, device: torch.device, warmup: int, steps: int, dtype):
    module.train()
    trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, dtype):
            output = module(inputs)
            loss = output.square().mean()
        loss.backward()
        optimizer.step()
    _sync(device)

    started = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, dtype):
            output = module(inputs)
            loss = output.square().mean()
        loss.backward()
        optimizer.step()
    _sync(device)
    elapsed = time.perf_counter() - started
    return elapsed / steps, tuple(output.shape)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--spatial-tokens", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--weights", choices=("DEFAULT", "NONE"), default="DEFAULT")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--channels-last", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable on this node. Allocate/enter a GPU node and rerun."
        )
    if args.batch_size < 1 or args.history < 1 or args.views < 1:
        raise ValueError("batch-size, history and views must be positive")
    if args.steps < 1 or args.warmup < 0:
        raise ValueError("steps must be positive and warmup must be non-negative")

    weights = None if args.weights == "NONE" else "DEFAULT"
    autocast_dtype = getattr(torch, args.dtype)
    raw = torch.rand(
        args.batch_size,
        args.history,
        args.views,
        3,
        args.height,
        args.width,
        device=device,
    )
    cached = torch.rand(
        args.batch_size,
        args.history,
        args.views,
        1,
        args.spatial_tokens,
        512,
        device=device,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )

    raw_encoder = ResNet(
        output_dim=256,
        resnet_model="resnet18",
        weights=weights,
        freeze_backbone=True,
        channels_last=args.channels_last,
    ).to(device)
    cached_encoder = CachedResNet18Encoder(
        output_dim=256,
        resnet_model="resnet18",
        weights=weights,
    ).to(device)

    raw_seconds, raw_shape = _measure(
        raw_encoder,
        raw,
        device=device,
        warmup=args.warmup,
        steps=args.steps,
        dtype=autocast_dtype,
    )
    cached_seconds, cached_shape = _measure(
        cached_encoder,
        cached,
        device=device,
        warmup=args.warmup,
        steps=args.steps,
        dtype=autocast_dtype,
    )

    print(f"device={device} batch={args.batch_size} history={args.history} views={args.views}")
    print(f"raw_shape={raw_shape} cached_shape={cached_shape}")
    print(f"raw_step_seconds={raw_seconds:.6f}")
    print(f"cached_step_seconds={cached_seconds:.6f}")
    print(f"speedup={raw_seconds / cached_seconds:.2f}x")


if __name__ == "__main__":
    main()
