"""Run an HPT checkpoint without importing any robot driver or rollout runner."""

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch


class MemoryHPTPolicy:
    """Single-sample inference using the checkpoint's transformed data schema.

    Inputs use raw schema keys, without a batch dimension or normalization.
    Outputs are action chunks in the checkpoint's original action units and
    representation. Robot-specific decoding and execution belong to the caller.
    """

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        embodiment: str,
        device: str = "cpu",
        precision: str = "fp32",
    ) -> "MemoryHPTPolicy":
        from egomimic.pl_utils.pl_model import ModelWrapper

        wrapper = ModelWrapper.load_from_checkpoint(
            str(Path(checkpoint).expanduser()), weights_only=False, map_location="cpu"
        )
        return cls(wrapper, embodiment=embodiment, device=device, precision=precision)

    def __init__(
        self, wrapper, *, embodiment: str, device: str = "cpu", precision: str = "fp32"
    ):
        from egomimic.rldb.embodiment.embodiment import get_embodiment_id

        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be fp32, fp16 or bf16")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.precision = precision
        self.embodiment = embodiment.lower()
        try:
            self.embodiment_id = get_embodiment_id(embodiment)
        except KeyError as exc:
            raise ValueError(
                f"Unknown embodiment {embodiment!r}; use the registered training domain name"
            ) from exc
        self.wrapper = wrapper.to(self.device).eval()
        self.model = self.wrapper.model
        self.model.device = self.device
        if self.embodiment_id not in self.model.ac_keys:
            raise ValueError(f"Checkpoint has no action head for {self.embodiment!r}")
        if getattr(self.model, "shared_ac_key", None) or getattr(
            self.model, "auxiliary_ac_keys", {}
        ).get(self.embodiment):
            raise ValueError(
                "This API currently supports one primary action head per embodiment"
            )
        self.schematic = self.model.data_schematic
        self.action_key = self.model.ac_keys[self.embodiment_id]
        self.action_shape = self._shape(self.action_key)
        if len(self.action_shape) != 2:
            raise ValueError(
                "Checkpoint action schema must have shape [horizon, action_dim]"
            )
        self.prediction_key = f"{self.embodiment}_{self.action_key}"

        policy = self.model.nets["policy"]
        policy.device = self.device
        head = policy.heads[self.embodiment]
        head_horizon = getattr(head, "action_horizon", self.action_shape[0])
        if head_horizon != self.action_shape[0]:
            raise ValueError("Checkpoint action schema and head horizons disagree")
        head_dim = getattr(head, "infer_ac_dims", {}).get(
            self.embodiment, self.action_shape[1]
        )
        if head_dim != self.action_shape[1]:
            raise ValueError("Checkpoint action schema and head dimensions disagree")
        temporal = getattr(policy, "temporal_memory_enabled", False)
        memory = getattr(policy, "temporal_memory", None)
        self.history_horizon = int(memory.history_horizon) if temporal else 1
        self.history_stride = (
            int(getattr(memory, "history_stride", 1)) if temporal else 1
        )
        self.input_shapes: dict[str, tuple[int, ...]] = {}
        self.camera_keys: set[str] = set()
        self.mask_keys: set[str] = set()
        self.temporal_keys: set[str] = set()
        modalities = getattr(policy, "temporal_modalities", None)
        for attribute in (
            "camera_keys",
            "proprio_keys",
            "lang_keys",
            "history_action_keys",
        ):
            for key in getattr(self.model, attribute, {}).get(self.embodiment_id, []):
                raw_key = self._raw_key(key)
                self.input_shapes[raw_key] = self._shape(key)
                if attribute == "camera_keys":
                    self.camera_keys.add(raw_key)
                modality = f"state_{key}" if attribute == "proprio_keys" else key
                if (
                    temporal
                    and attribute in {"camera_keys", "proprio_keys"}
                    and (modalities is None or modality in modalities)
                ):
                    self.temporal_keys.add(raw_key)
        history_actions = getattr(self.model, "history_action_keys", {}).get(
            self.embodiment_id, []
        )
        if temporal:
            self._add_mask("history_pad_mask")
        if history_actions:
            self._add_mask("history_action_pad_mask")

    def _raw_key(self, key: str) -> str:
        raw_key = self.schematic.keyname_to_zarr_key(key, self.embodiment_id)
        if raw_key is None:
            raise ValueError(
                f"Checkpoint is missing the raw schema mapping for {key!r}"
            )
        return raw_key

    def _shape(self, key: str) -> tuple[int, ...]:
        try:
            shape = tuple(self.schematic.key_shape(key, self.embodiment_id))
            if not shape or any(not isinstance(dim, int) or dim < 1 for dim in shape):
                raise ValueError
            return shape
        except (TypeError, ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Checkpoint needs an inferred data shape for {key!r}"
            ) from exc

    def _add_mask(self, key: str) -> None:
        raw_key = self._raw_key(key)
        self.input_shapes[raw_key] = (self.history_horizon,)
        self.mask_keys.add(raw_key)

    def describe(self) -> dict:
        """Return the unbatched input contract, suitable for JSON inspection."""
        return {
            "embodiment": self.embodiment,
            "inputs": self.input_shapes,
            "rgb_camera_keys": sorted(self.camera_keys),
            "boolean_mask_keys": sorted(self.mask_keys),
            "temporal_observation_keys": sorted(self.temporal_keys),
            "history_horizon": self.history_horizon,
            "history_stride": self.history_stride,
            "action_key": self.action_key,
            "action_shape": self.action_shape,
        }

    def predict(
        self, observation: Mapping[str, np.ndarray | torch.Tensor]
    ) -> np.ndarray:
        """Predict [horizon, action_dim] from one already assembled observation."""
        missing = self.input_shapes.keys() - observation.keys()
        extra = observation.keys() - self.input_shapes.keys()
        if missing or extra:
            raise ValueError(
                f"Observation schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        sample = {}
        for key, shape in self.input_shapes.items():
            tensor = torch.as_tensor(observation[key]).detach().clone()
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{key!r} expects unbatched shape {shape}, got {tuple(tensor.shape)}"
                )
            if key in self.mask_keys:
                if tensor.dtype != torch.bool:
                    raise ValueError(f"{key!r} must be a boolean validity mask")
                if key == self._raw_key("history_pad_mask") and not tensor[-1]:
                    raise ValueError("The latest observation must be valid")
            else:
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"{key!r} contains non-finite values")
                if key in self.camera_keys and (
                    not tensor.is_floating_point()
                    or tensor.min() < 0
                    or tensor.max() > 1
                ):
                    raise ValueError(
                        f"{key!r} must be RGB float CHW (or TCHW) in [0, 1]"
                    )
                tensor = tensor.float()
            sample[key] = tensor.unsqueeze(0)
        # HPT uses this reference only to determine the output chunk shape.
        sample[self._raw_key(self.action_key)] = torch.zeros((1, *self.action_shape))
        autocast = nullcontext()
        if self.device.type == "cuda" and self.precision != "fp32":
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            autocast = torch.autocast(device_type="cuda", dtype=dtype)
        with torch.inference_mode(), autocast:
            batch = self.model.process_batch_for_training({self.embodiment: sample})
            prediction = self.model.forward_eval(batch)[self.prediction_key]
        if (
            tuple(prediction.shape) != (1, *self.action_shape)
            or not torch.isfinite(prediction).all()
        ):
            raise ValueError(
                "Model returned a non-finite action chunk or an unexpected shape"
            )
        return prediction[0].detach().float().cpu().numpy().copy()
