"""PingTi History-HPT rollout using asynchronous RK3588 RKNN inference.

The control semantics intentionally match
``pingti_hpt_joint_receding_rollout_async_resnet.py``:

* every live observation is submitted in order to one background encoder;
* the query boundary waits for the feature from that exact observation;
* action prediction starts only after that barrier, so image and proprioception
  belong to the same query state;
* action resampling, queueing, blending, safety, logging, and motor opt-in are
  inherited unchanged from the Laptop rollout.

The two ResNet18 camera encoders run concurrently on NPU cores 0 and 1.  Once
eight real observations are available, TemporalMemory, the HPT trunk, and the
flow-matching head use the all-valid RKNN graphs.  Startup queries with a padded
history retain the checkpoint's exact mask semantics by using the PyTorch CPU
feature path; the flow-matching velocity evaluations still use RKNN.
"""

from __future__ import annotations

import argparse
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from egomimic.robot import pingti_hpt_joint_receding_rollout as sync_rollout
from egomimic.robot.pingti_hpt_joint_receding_rollout_async_resnet import (
    AsyncResNetPingtiHPTPolicy,
)
from egomimic.robot.so100_hpt_receding_rollout_async_resnet import (
    AsyncResNetConfig,
    ObservationPacket,
    _async_argument_parser,
    close_live_instances,
    run_benchmark,
)


@dataclass(frozen=True)
class RKNNPolicyConfig:
    resnet_dir: Path
    transformer_dir: Path
    query_frequency: int
    history_window_only: bool
    fm_steps: int | None


class _RKNNFlowStep(torch.nn.Module):
    """Drop-in flow velocity module backed by one RKNN runtime."""

    def __init__(self, runtime: Any, npu_lock: threading.Lock) -> None:
        super().__init__()
        object.__setattr__(self, "_runtime", runtime)
        object.__setattr__(self, "_npu_lock", npu_lock)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args, kwargs
        inputs = [
            np.ascontiguousarray(value.detach().cpu().numpy())
            for value in (noisy_action, timestep, condition)
        ]
        with self._npu_lock:
            output = self._runtime.inference(inputs=inputs)[0]
        return torch.from_numpy(np.asarray(output).reshape(noisy_action.shape))


class AsyncRKNNPingtiHPTPolicy(AsyncResNetPingtiHPTPolicy):
    """Laptop async policy semantics with all steady-state compute on RK3588."""

    live_instances: list["AsyncRKNNPingtiHPTPolicy"] = []
    rknn_config: RKNNPolicyConfig | None = None
    history_encoder_name = "async-rknn-resnet-per-observation"
    log_prefix = "[pingti-async-rknn]"
    worker_name = "pingti-history-rknn-resnet-worker"

    def __init__(self, *args, **kwargs) -> None:
        if self.rknn_config is None:
            raise RuntimeError("RKNN policy paths were not configured")
        super().__init__(*args, **kwargs)

        self._rknn_closed = False
        self._npu_lock = threading.Lock()
        self._resnet_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="pingti-rknn-camera",
        )
        self._camera_runtimes: dict[str, Any] = {}
        self._transformer_runtimes: dict[str, Any] = {}
        self._original_forward_features = self.policy_model.forward_features
        self._steps_since_query: int | None = None
        self._feature_submissions = 0
        self._feature_skips = 0

        try:
            self._initialize_rknn()
        except BaseException:
            self._resnet_executor.shutdown(wait=True)
            # The async worker was started by the Laptop-compatible base class.
            super().close_async()
            raise

    @staticmethod
    def _load_runtime(path: Path, core_mask: int):
        from rknnlite.api import RKNNLite

        runtime = RKNNLite(verbose=False)
        status = runtime.load_rknn(str(path))
        if status != 0:
            raise RuntimeError(f"load_rknn({path}) failed with status {status}")
        status = runtime.init_runtime(core_mask=core_mask)
        if status != 0:
            runtime.release()
            raise RuntimeError(f"init_runtime({path}) failed with status {status}")
        return runtime

    @staticmethod
    def _require_file(path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f"Required RKNN model is missing: {path}")
        return path

    def _initialize_rknn(self) -> None:
        from rknnlite.api import RKNNLite

        config = self.rknn_config
        assert config is not None
        if self.device.type != "cpu":
            raise ValueError("Rock5B RKNN rollout requires --device cpu")
        if not self.uses_temporal_history:
            raise ValueError("Rock5B RKNN rollout requires a temporal-history checkpoint")
        if self.history_horizon != 8 or self.history_stride != 1:
            raise ValueError(
                "The deployed RKNN graph is static History8/stride1, but checkpoint "
                f"uses history_horizon={self.history_horizon}, "
                f"history_stride={self.history_stride}"
            )
        if self.action_horizon != 100 or self.action_dim != 6:
            raise ValueError(
                "The deployed RKNN flow graph requires action shape (100,6), got "
                f"({self.action_horizon},{self.action_dim})"
            )
        if self.expected_camera_keys != ["front_img_1", "front_img_2"]:
            raise ValueError(
                "The deployed RKNN encoders require camera keys "
                f"['front_img_1', 'front_img_2'], got {self.expected_camera_keys}"
            )
        if self.history_actions_enabled:
            raise ValueError(
                "The deployed all-NPU token graph is for camera-only history; pass "
                "--no-use-history-actions"
            )

        if config.fm_steps is not None:
            if config.fm_steps < 1:
                raise ValueError("--rknn-fm-steps must be positive")
            self.head.num_inference_steps = int(config.fm_steps)
            self.num_inference_steps = int(config.fm_steps)

        camera_cores = (RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1)
        for camera_key, core in zip(self.expected_camera_keys, camera_cores):
            path = self._require_file(
                config.resnet_dir / f"{camera_key}_640x480_fp16.rknn"
            )
            self._camera_runtimes[camera_key] = self._load_runtime(path, core)

        transformer_models = {
            "tokens_no_mask": "hpt_history8_tokens_no_mask_fp16.rknn",
            "trunk": "hpt_trunk_fp16.rknn",
            "flow_step": "hpt_flow_step_fp16.rknn",
        }
        for name, filename in transformer_models.items():
            path = self._require_file(config.transformer_dir / filename)
            self._transformer_runtimes[name] = self._load_runtime(
                path,
                RKNNLite.NPU_CORE_0_1_2,
            )

        self.policy_model.forward_features = types.MethodType(
            self._forward_features_rknn_or_cpu,
            self.policy_model,
        )
        self.head.model = _RKNNFlowStep(
            self._transformer_runtimes["flow_step"],
            self._npu_lock,
        )
        print(
            f"{self.log_prefix} resnet_dir={config.resnet_dir} "
            f"transformer_dir={config.transformer_dir} "
            "startup_features=cpu_masked steady_state=all_npu_no_mask "
            f"history_window_only={config.history_window_only} "
            f"query_frequency={config.query_frequency} "
            f"fm_steps={self.head.num_inference_steps}"
        )

    def record_observation(
        self,
        image: np.ndarray,
        policy_state: np.ndarray,
        extra_raw_states: dict[str, np.ndarray] | None = None,
        *,
        wrist_image: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Submit only observations that can survive in History8 at query time.

        For query_frequency=25 and History8, the exact query input consists of
        steps 18..25.  Encoding steps 1..17 cannot affect the prediction because
        the bounded history deque would evict them before step 25.  Camera
        capture, proprioception reads, video, actions, and safety still run on
        every control step in the inherited rollout loop.
        """
        config = self.rknn_config
        assert config is not None
        should_submit = True
        if config.history_window_only and self._steps_since_query is not None:
            self._steps_since_query += 1
            first_required_step = config.query_frequency - (
                self.history_buffer_horizon - 1
            )
            should_submit = self._steps_since_query >= first_required_step
        if not should_submit:
            self._feature_skips += 1
            return
        self._feature_submissions += 1
        super().record_observation(
            image,
            policy_state,
            extra_raw_states,
            wrist_image=wrist_image,
            timestamp=timestamp,
        )

    def predict_from_history(self) -> np.ndarray:
        prediction = super().predict_from_history()
        self._steps_since_query = 0
        return prediction

    def reset_history(self) -> None:
        super().reset_history()
        self._steps_since_query = None
        self._feature_submissions = 0
        self._feature_skips = 0

    def async_summary(self) -> dict[str, Any]:
        summary = super().async_summary()
        summary["history_window_scheduler"] = {
            "enabled": bool(
                self.rknn_config is not None
                and self.rknn_config.history_window_only
            ),
            "query_frequency": (
                None
                if self.rknn_config is None
                else self.rknn_config.query_frequency
            ),
            "history_buffer_horizon": self.history_buffer_horizon,
            "feature_submissions": self._feature_submissions,
            "feature_skips": self._feature_skips,
        }
        return summary

    def _encode_camera(self, camera_key: str, image_nhwc: np.ndarray) -> torch.Tensor:
        output = self._camera_runtimes[camera_key].inference(
            inputs=[image_nhwc],
            data_format=["nhwc"],
        )[0]
        value = np.asarray(output).reshape(1, 1, 1, 300, 256)
        return torch.from_numpy(value)

    def _encode_packet(self, packet: ObservationPacket) -> None:
        state = np.asarray(packet.policy_state, dtype=np.float32)
        if state.shape != (self.action_dim,):
            raise ValueError(
                f"Policy state must have shape ({self.action_dim},), got {state.shape}"
            )
        raw_states = {self.raw_state_key: state.copy()}
        for raw_key, value in packet.extra_raw_states.items():
            raw_states[raw_key] = np.asarray(value, dtype=np.float32).copy()
        missing_states = set(self.expected_raw_proprio_keys.values()) - set(raw_states)
        if missing_states:
            raise ValueError(
                "Missing live proprio values required by the checkpoint: "
                f"{sorted(missing_states)}"
            )

        camera_tensors = self._camera_tensors(packet.image, packet.wrist_image)
        image_inputs: dict[str, np.ndarray] = {}
        with torch.inference_mode():
            for camera_key in self.expected_camera_keys:
                image_tensor = camera_tensors[camera_key]
                if self.wrapper.model.eval_image_augs:
                    image_tensor = self.wrapper.model.eval_image_augs(image_tensor)
                if tuple(image_tensor.shape) != (1, 3, 480, 640):
                    raise ValueError(
                        "The deployed RKNN camera graph requires preprocessed shape "
                        f"(1,3,480,640), got {tuple(image_tensor.shape)}"
                    )
                image_inputs[camera_key] = np.ascontiguousarray(
                    image_tensor.numpy().transpose(0, 2, 3, 1)
                )

        # The outer lock prevents a policy graph from using all three NPU cores
        # while the two camera contexts are active.  The two camera calls still
        # run concurrently inside this critical section on cores 0 and 1.
        with self._npu_lock:
            futures = {
                key: self._resnet_executor.submit(
                    self._encode_camera,
                    key,
                    image_inputs[key],
                )
                for key in self.expected_camera_keys
            }
            encoded_cameras = {
                key: future.result() for key, future in futures.items()
            }

        self._observation_history.append(
            {
                "encoded_cameras": encoded_cameras,
                "raw_states": raw_states,
                "timestamp": packet.timestamp,
                "sequence": packet.sequence,
            }
        )

    def _forward_features_rknn_or_cpu(
        self,
        policy_self,
        domain: str,
        data: dict[str, torch.Tensor],
    ):
        del policy_self
        history_mask = data.get("history_pad_mask")
        all_valid = history_mask is not None and bool(torch.all(history_mask).item())
        if not all_valid:
            # The no-mask NPU export is only numerically valid after History8
            # fills.  Preserve the Laptop checkpoint's exact padding behavior.
            return self._original_forward_features(domain, data)

        inputs = [
            np.ascontiguousarray(data[key].detach().cpu().numpy())
            for key in (
                "front_img_1",
                "front_img_2",
                "state_joint_pos",
                "state_joint_load",
            )
        ]
        with self._npu_lock:
            tokens = self._transformer_runtimes["tokens_no_mask"].inference(
                inputs=inputs
            )[0]
            token_value = np.ascontiguousarray(
                np.asarray(tokens).reshape(1, 144, 256)
            )
            features = self._transformer_runtimes["trunk"].inference(
                inputs=[token_value]
            )[0]
        return torch.from_numpy(np.asarray(features).reshape(1, 64, 256)), []

    def close_async(self) -> None:
        if self._rknn_closed:
            return
        self._rknn_closed = True
        try:
            super().close_async()
        finally:
            self._resnet_executor.shutdown(wait=True)
            for runtime in self._camera_runtimes.values():
                runtime.release()
            for runtime in self._transformer_runtimes.values():
                runtime.release()
            self._camera_runtimes.clear()
            self._transformer_runtimes.clear()


def _rknn_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--rknn-resnet-dir",
        required=True,
        help="Directory containing the two 640x480 camera encoder RKNN files.",
    )
    parser.add_argument(
        "--rknn-transformer-dir",
        required=True,
        help="Directory containing Toolkit 2.3.2 token/trunk/flow RKNN files.",
    )
    parser.add_argument(
        "--rknn-history-window-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Encode only the final History8 observations before each query. "
            "This is query-equivalent for the deployed stride-1 checkpoint."
        ),
    )
    parser.add_argument(
        "--rknn-fm-steps",
        type=int,
        default=None,
        help="Override the checkpoint flow-matching integration steps.",
    )
    parser.add_argument("--help-rknn", action="store_true")
    return parser


def _split_args() -> tuple[argparse.Namespace, argparse.Namespace, argparse.Namespace]:
    rknn_parser = _rknn_argument_parser()
    rknn_args, after_rknn = rknn_parser.parse_known_args()
    async_parser = _async_argument_parser()
    original = sys.argv
    try:
        sys.argv = [original[0], *after_rknn]
        async_args, remaining = async_parser.parse_known_args()
        if rknn_args.help_rknn:
            rknn_parser.print_help()
            raise SystemExit(0)
        if async_args.help_async_resnet:
            async_parser.print_help()
            raise SystemExit(0)
        sys.argv = [original[0], *remaining]
        rollout_args = sync_rollout.parse_args()
    finally:
        sys.argv = original
    return rollout_args, async_args, rknn_args


def main() -> None:
    args, async_args, rknn_args = _split_args()
    if async_args.async_resnet_queue_size < 1:
        raise ValueError("--async-resnet-queue-size must be positive")
    if async_args.async_resnet_query_timeout_s <= 0:
        raise ValueError("--async-resnet-query-timeout-s must be positive")

    AsyncRKNNPingtiHPTPolicy.async_config = AsyncResNetConfig(
        queue_size=async_args.async_resnet_queue_size,
        query_timeout_s=async_args.async_resnet_query_timeout_s,
        copy_images=async_args.async_resnet_copy_images,
    )
    AsyncRKNNPingtiHPTPolicy.rknn_config = RKNNPolicyConfig(
        resnet_dir=Path(rknn_args.rknn_resnet_dir).expanduser(),
        transformer_dir=Path(rknn_args.rknn_transformer_dir).expanduser(),
        query_frequency=int(args.query_frequency),
        history_window_only=bool(rknn_args.rknn_history_window_only),
        fm_steps=rknn_args.rknn_fm_steps,
    )

    if async_args.async_resnet_benchmark_steps:
        run_benchmark(
            args,
            steps=async_args.async_resnet_benchmark_steps,
            warmup=async_args.async_resnet_benchmark_warmup,
            policy_cls=AsyncRKNNPingtiHPTPolicy,
            bgr_to_rgb=False,
            log_prefix="[pingti-async-rknn-benchmark]",
        )
        return

    original_policy = sync_rollout.SO100HPTPolicy
    sync_rollout.SO100HPTPolicy = AsyncRKNNPingtiHPTPolicy
    try:
        sync_rollout.run(args)
    finally:
        sync_rollout.SO100HPTPolicy = original_policy
        close_live_instances(AsyncRKNNPingtiHPTPolicy)


if __name__ == "__main__":
    main()
