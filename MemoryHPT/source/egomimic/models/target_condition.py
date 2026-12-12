"""Optional target-condition token for HPT policies."""

from __future__ import annotations

import torch
import torch.nn as nn


class OptionalTargetConditionStem(nn.Module):
    """Encode a bbox condition while giving no-target an explicit NULL token.

    The valid bit is not left for the network to infer: it gates between a
    learned NULL token and the encoded target.  During training, condition
    dropout converts a fraction of valid examples into NULL examples so the
    policy remains usable before a target has been committed.
    """

    def __init__(
        self,
        input_dim: int = 10,
        output_dim: int = 256,
        widths: list[int] | tuple[int, ...] = (256, 256),
        condition_dropout: float = 0.25,
        max_age_s: float = 2.0,
        velocity_scale: float = 4.0,
        learned_null: bool = True,
        **_kwargs,
    ) -> None:
        super().__init__()
        # The ten input dimensions are semantic scalar fields, not a sequence
        # of positions.  HPT normally adds a sinusoidal embedding before each
        # stem (useful for visual/spatial features); doing that here would add
        # 1.0 to cx, w, age, vy, and vh before canonicalization and destroy
        # part of the target signal.
        self.add_input_positional_embedding = False
        if input_dim != 10:
            raise ValueError("OptionalTargetConditionStem expects input_dim=10")
        if not 0.0 <= float(condition_dropout) <= 1.0:
            raise ValueError("condition_dropout must be in [0, 1]")
        if max_age_s <= 0 or velocity_scale <= 0:
            raise ValueError("max_age_s and velocity_scale must be positive")
        dims = [input_dim, *[int(width) for width in widths], output_dim]
        layers: list[nn.Module] = []
        for index in range(len(dims) - 1):
            layers.append(nn.Linear(dims[index], dims[index + 1]))
            if index + 1 < len(dims) - 1:
                layers.extend((nn.LayerNorm(dims[index + 1]), nn.SiLU()))
        self.net = nn.Sequential(*layers)
        # HPT inspects this public attribute on every instantiated stem when
        # deciding whether random horizon masking applies.
        self.specs = _kwargs.get("specs")
        self.condition_dropout = float(condition_dropout)
        self.max_age_s = float(max_age_s)
        self.velocity_scale = float(velocity_scale)
        null = torch.zeros(1, 1, output_dim)
        self.null_token = nn.Parameter(null, requires_grad=bool(learned_null))

    @property
    def device(self):
        return next(self.parameters()).device

    def _canonicalize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] != 10:
            raise ValueError(f"Expected target condition dimension 10, got {tuple(x.shape)}")
        # HPT supplies [B,T,N,D]. Collapse T/N because this condition is
        # deliberately current-frame only.
        flat = x.reshape(x.shape[0], -1, x.shape[-1])[:, -1]
        present = flat[:, :1] >= 0.5
        clean = flat.clone()
        clean[:, :1] = present.to(clean.dtype)
        clean[:, 1:5] = clean[:, 1:5].clamp(0.0, 1.0)
        clean[:, 5:6] = (clean[:, 5:6] / self.max_age_s).clamp(0.0, 1.0)
        clean[:, 6:10] = (clean[:, 6:10] / self.velocity_scale).clamp(-1.0, 1.0)
        return clean, present

    def compute_latent(self, x: torch.Tensor) -> torch.Tensor:
        clean, present = self._canonicalize(x)
        if self.training and self.condition_dropout > 0.0:
            keep = torch.rand(
                (clean.shape[0], 1), device=clean.device, dtype=clean.dtype
            ) >= self.condition_dropout
            present = present & keep.bool()
        encoded = self.net(clean).unsqueeze(1)
        null = self.null_token.expand(clean.shape[0], -1, -1)
        return torch.where(present.unsqueeze(-1), encoded, null)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compute_latent(x)
