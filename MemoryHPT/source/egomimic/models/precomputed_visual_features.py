"""Visual encoders for training from precomputed ResNet spatial features.

The hybrid encoder accepts either raw RGB images during rollout or cached
ResNet backbone features during training.  Keeping both paths in one module
means checkpoints trained with the feature-cache pipeline remain directly
usable by the existing rollout scripts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from egomimic.models.hpt_nets import PolicyStem


class CachedResNet18Encoder(PolicyStem):
    """Frozen ResNet18 plus a trainable projection with a cached-feature path.

    Raw input has shape ``[B, T, N, 3, H, W]``.  Cached input has shape
    ``[B, T, N, 1, S, 512]``, where ``S`` is the flattened ResNet spatial
    grid.  Both paths return ``[B, T, N, S, output_dim]``.
    """

    CACHE_CHANNELS = 512

    def __init__(
        self,
        output_dim: int = 256,
        weights: str | None = "DEFAULT",
        resnet_model: str = "resnet18",
        input_dim: int = CACHE_CHANNELS,
        backbone_checkpoint_path: str | None = None,
        backbone_state_prefix: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if resnet_model != "resnet18":
            raise ValueError(
                f"CachedResNet18Encoder only supports resnet18, got {resnet_model!r}"
            )
        if int(input_dim) != self.CACHE_CHANNELS:
            raise ValueError(
                f"Cached ResNet18 features must have {self.CACHE_CHANNELS} "
                f"channels, got {input_dim}"
            )

        pretrained_model = torchvision.models.resnet18(weights=weights)
        self.net = nn.Sequential(*list(pretrained_model.children())[:-2])
        if backbone_checkpoint_path is not None:
            self._load_backbone_checkpoint(
                backbone_checkpoint_path,
                state_prefix=backbone_state_prefix,
            )
        self.proj = nn.Linear(self.CACHE_CHANNELS, int(output_dim))
        self.out_dim = int(output_dim)

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            # This is a fixed preprocessing constant, not learned state. Keeping
            # it out of state_dict makes raw-ResNet checkpoints strict-loadable.
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )
        self._freeze_backbone()

    def _load_backbone_checkpoint(
        self,
        checkpoint_path: str,
        *,
        state_prefix: str | None,
    ) -> None:
        """Load only this camera's ResNet backbone from a policy checkpoint.

        The projection, temporal memory, HPT trunk, and action head are left at
        their fresh initialization.  This is important for scratch policy
        training from a feature cache produced by a task-adapted backbone: the
        raw-image rollout path must use the exact same feature space as the
        offline cache.
        """
        if not state_prefix:
            raise ValueError(
                "backbone_state_prefix is required when "
                "backbone_checkpoint_path is set"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        if not isinstance(state_dict, dict):
            raise TypeError(
                f"Checkpoint {checkpoint_path!r} does not contain a state dict"
            )

        prefix = state_prefix if state_prefix.endswith(".") else f"{state_prefix}."
        backbone_state = {
            key[len(prefix) :]: value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }
        if not backbone_state:
            raise KeyError(
                f"No backbone tensors with prefix {prefix!r} in "
                f"{checkpoint_path!r}"
            )
        self.net.load_state_dict(backbone_state, strict=True)

    def _freeze_backbone(self) -> None:
        for parameter in self.net.parameters():
            parameter.requires_grad = False
        self.net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # Parent HPT.train() must never make frozen BatchNorm layers mutable.
        self.net.eval()
        return self

    def extract_backbone_features(self, images: torch.Tensor) -> torch.Tensor:
        """Encode normalized spatial features for offline caching.

        Args:
            images: RGB floats in ``[0, 1]`` with shape ``[B, 3, H, W]``.

        Returns:
            Tensor with shape ``[B, 1, S, 512]``.  The singleton dimension is
            retained so the existing camera data path can distinguish cached
            features from raw images without changes.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                f"Expected raw RGB images [B, 3, H, W], got {tuple(images.shape)}"
            )
        normalized = (images - self.image_mean) / self.image_std
        with torch.no_grad():
            feature_map = self.net(normalized)
        spatial_features = feature_map.flatten(2).transpose(1, 2)
        return spatial_features.unsqueeze(1)

    def _forward_raw_images(self, x: torch.Tensor) -> torch.Tensor:
        batch, horizon, views, channels, height, width = x.shape
        images = x.reshape(batch * horizon * views, channels, height, width)
        features = self.extract_backbone_features(images).squeeze(1)
        projected = self.proj(features)
        return projected.reshape(
            batch,
            horizon,
            views,
            projected.shape[-2],
            projected.shape[-1],
        )

    def _forward_cached_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-3] != 1 or x.shape[-1] != self.CACHE_CHANNELS:
            raise ValueError(
                f"Cached features must be [B, T, N, 1, S, 512], got {tuple(x.shape)}"
            )
        return self.proj(x.squeeze(-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 6:
            raise ValueError(
                "CachedResNet18Encoder expects a six-dimensional tensor, "
                f"got {tuple(x.shape)}"
            )
        if x.shape[3] == 3:
            return self._forward_raw_images(x)
        return self._forward_cached_features(x)
