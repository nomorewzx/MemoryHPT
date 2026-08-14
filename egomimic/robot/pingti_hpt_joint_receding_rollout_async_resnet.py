"""PingTi HPT rollout with asynchronous temporal-history ResNet encoding.

This is the PingTi counterpart of
``so100_hpt_receding_rollout_async_resnet.py``. It deliberately keeps the
existing synchronous PingTi entry point unchanged for A/B tests and reuses its
robot source, safety checks, action queue, logging, video, and torque-on-
disconnect behavior.

Only history-image encoding moves to a worker thread. The control thread
enqueues every real observation without waiting; a policy query waits until the
latest observation has been encoded before running TemporalMemory, HPT, and the
flow-matching head. History horizon, stride, modalities, and action-history
usage are read from the checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import pingti_hpt_joint_receding_rollout as sync_rollout
from egomimic.robot.so100_hpt_receding_rollout_async_resnet import (
    AsyncResNetConfig,
    AsyncResNetSO100HPTPolicy,
    _async_argument_parser,
    close_live_instances,
    run_benchmark,
)


class AsyncResNetPingtiHPTPolicy(AsyncResNetSO100HPTPolicy):
    """Async history encoder with PingTi-specific diagnostics."""

    live_instances: list["AsyncResNetPingtiHPTPolicy"] = []
    log_prefix = "[pingti-async-resnet]"
    worker_name = "pingti-history-resnet-worker"


def _split_args() -> tuple[argparse.Namespace, argparse.Namespace]:
    async_parser = _async_argument_parser()
    async_args, remaining = async_parser.parse_known_args()
    if async_args.help_async_resnet:
        async_parser.print_help()
        raise SystemExit(0)

    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        rollout_args = sync_rollout.parse_args()
    finally:
        sys.argv = original
    return rollout_args, async_args


def main() -> None:
    args, async_args = _split_args()
    if async_args.async_resnet_queue_size < 1:
        raise ValueError("--async-resnet-queue-size must be positive")
    if async_args.async_resnet_query_timeout_s <= 0:
        raise ValueError("--async-resnet-query-timeout-s must be positive")
    AsyncResNetPingtiHPTPolicy.async_config = AsyncResNetConfig(
        queue_size=async_args.async_resnet_queue_size,
        query_timeout_s=async_args.async_resnet_query_timeout_s,
        copy_images=async_args.async_resnet_copy_images,
    )

    if async_args.async_resnet_benchmark_steps:
        run_benchmark(
            args,
            steps=async_args.async_resnet_benchmark_steps,
            warmup=async_args.async_resnet_benchmark_warmup,
            policy_cls=AsyncResNetPingtiHPTPolicy,
            bgr_to_rgb=False,
            log_prefix="[pingti-async-resnet-benchmark]",
        )
        return

    original_policy = sync_rollout.SO100HPTPolicy
    sync_rollout.SO100HPTPolicy = AsyncResNetPingtiHPTPolicy
    try:
        sync_rollout.run(args)
    finally:
        sync_rollout.SO100HPTPolicy = original_policy
        close_live_instances(AsyncResNetPingtiHPTPolicy)


if __name__ == "__main__":
    main()
