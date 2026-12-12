"""Target-conditioned PingTi rollout with asynchronous History-8 ResNet.

This is a separate entry point.  It composes the validated optional-target
consumer/online causal tracker with the existing asynchronous history-image
encoder, leaving both established rollout scripts unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import (
    pingti_hpt_target_conditioned_receding_rollout as target_rollout,
)
from egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet import (
    AsyncResNetPingtiHPTPolicy,
)
from egomimic.robot.so100_hpt_receding_rollout_async_resnet import (
    AsyncResNetConfig,
    _async_argument_parser,
    close_live_instances,
)


class TargetConditionedAsyncResNetPingtiHPTPolicy(
    target_rollout.TargetConditionedPolicy,
    AsyncResNetPingtiHPTPolicy,
):
    """History8 HPT Base with optional target tokens and async ResNet."""

    live_instances: list["TargetConditionedAsyncResNetPingtiHPTPolicy"] = []
    log_prefix = "[pingti-target-async-resnet]"
    worker_name = "pingti-target-history-resnet-worker"


def main() -> None:
    async_parser = _async_argument_parser()
    async_args, remaining = async_parser.parse_known_args()
    if async_args.help_async_resnet:
        async_parser.print_help()
        raise SystemExit(0)
    if async_args.async_resnet_queue_size < 1:
        raise ValueError("--async-resnet-queue-size must be positive")
    if async_args.async_resnet_query_timeout_s <= 0:
        raise ValueError("--async-resnet-query-timeout-s must be positive")
    if async_args.async_resnet_benchmark_steps:
        raise ValueError(
            "Use benchmark_target_conditioned_rollout_pipeline.py for the "
            "combined target-tracker benchmark"
        )

    TargetConditionedAsyncResNetPingtiHPTPolicy.async_config = AsyncResNetConfig(
        queue_size=async_args.async_resnet_queue_size,
        query_timeout_s=async_args.async_resnet_query_timeout_s,
        copy_images=async_args.async_resnet_copy_images,
    )

    original_argv = sys.argv
    original_policy = target_rollout.TargetConditionedPolicy
    try:
        sys.argv = [original_argv[0], *remaining]
        target_rollout.TargetConditionedPolicy = (
            TargetConditionedAsyncResNetPingtiHPTPolicy
        )
        target_rollout.main()
    finally:
        sys.argv = original_argv
        target_rollout.TargetConditionedPolicy = original_policy
        close_live_instances(TargetConditionedAsyncResNetPingtiHPTPolicy)


if __name__ == "__main__":
    main()
