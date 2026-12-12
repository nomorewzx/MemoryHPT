from __future__ import annotations

import torch
import torch.nn as nn

from egomimic.models.hpt_nets import CrossAttention, MLP


class TemporalMemoryLayer(nn.Module):
    """One Perceiver-style history aggregation layer."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_head: int,
        dropout: float,
        mlp_ratio: int,
    ) -> None:
        super().__init__()
        self.cross_norm = nn.LayerNorm(embed_dim)
        self.context_norm = nn.LayerNorm(embed_dim)
        self.cross_attn = CrossAttention(
            embed_dim,
            heads=num_heads,
            dim_head=dim_head,
            dropout=dropout,
        )
        self.self_norm = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=embed_dim * mlp_ratio,
            drop=dropout,
        )

    def forward(
        self,
        latents: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        latents = latents + self.cross_attn(
            self.cross_norm(latents),
            self.context_norm(context),
            mask=context_mask,
        )
        normalized = self.self_norm(latents)
        attended, _ = self.self_attn(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        latents = latents + attended
        return latents + self.mlp(self.mlp_norm(latents))


class TemporalMemory(nn.Module):
    """Compress per-frame, per-modality tokens into a fixed memory token set."""

    def __init__(
        self,
        *,
        embed_dim: int,
        history_horizon: int = 16,
        history_stride: int = 1,
        num_memory_tokens: int = 16,
        num_layers: int = 2,
        num_heads: int = 8,
        dim_head: int | None = None,
        dropout: float = 0.1,
        mlp_ratio: int = 4,
        max_modalities: int = 16,
    ) -> None:
        super().__init__()
        if history_horizon < 1:
            raise ValueError("history_horizon must be positive")
        if history_stride < 1:
            raise ValueError("history_stride must be positive")
        if num_memory_tokens < 1:
            raise ValueError("num_memory_tokens must be positive")
        if max_modalities < 1:
            raise ValueError("max_modalities must be positive")

        dim_head = dim_head or embed_dim // num_heads
        self.history_horizon = int(history_horizon)
        # Stored in the module/checkpoint schema so rollout reconstructs the
        # same temporal sampling used by the training dataset.
        self.history_stride = int(history_stride)
        self.max_modalities = int(max_modalities)
        self.latents = nn.Parameter(
            torch.randn(1, num_memory_tokens, embed_dim) * 0.02
        )
        self.time_embedding = nn.Parameter(
            torch.randn(1, history_horizon, 1, embed_dim) * 0.02
        )
        self.modality_embedding = nn.Parameter(
            torch.randn(1, max_modalities, 1, 1, embed_dim) * 0.02
        )
        self.layers = nn.ModuleList(
            [
                TemporalMemoryLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dim_head=dim_head,
                    dropout=dropout,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        modality_tokens: list[torch.Tensor],
        modality_masks: list[torch.Tensor],
    ) -> torch.Tensor:
        if not modality_tokens:
            raise ValueError("TemporalMemory requires at least one modality")
        if len(modality_tokens) != len(modality_masks):
            raise ValueError("Each temporal modality must have a validity mask")
        if len(modality_tokens) > self.max_modalities:
            raise ValueError(
                f"Received {len(modality_tokens)} temporal modalities, "
                f"but max_modalities={self.max_modalities}"
            )

        contexts = []
        masks = []
        for modality_idx, (tokens, valid_mask) in enumerate(
            zip(modality_tokens, modality_masks)
        ):
            if tokens.ndim != 4:
                raise ValueError(
                    "Temporal modality tokens must have shape [B, T, K, D], "
                    f"got {tuple(tokens.shape)}"
                )
            batch_size, horizon, tokens_per_frame, _ = tokens.shape
            if horizon > self.history_horizon:
                raise ValueError(
                    f"Input history {horizon} exceeds configured horizon "
                    f"{self.history_horizon}"
                )
            if tuple(valid_mask.shape) != (batch_size, horizon):
                raise ValueError(
                    "History mask must have shape [B, T], "
                    f"got {tuple(valid_mask.shape)}"
                )

            time_embedding = self.time_embedding[
                :, self.history_horizon - horizon :
            ]
            modality_embedding = self.modality_embedding[:, modality_idx]
            tokens = tokens + time_embedding + modality_embedding
            contexts.append(tokens.reshape(batch_size, -1, tokens.shape[-1]))
            masks.append(
                valid_mask.to(dtype=torch.bool)
                .unsqueeze(-1)
                .expand(-1, -1, tokens_per_frame)
                .reshape(batch_size, -1)
            )

        context = torch.cat(contexts, dim=1)
        context_mask = torch.cat(masks, dim=1)
        if not torch.all(context_mask.any(dim=1)):
            raise ValueError(
                "Every sample needs at least one valid history context token"
            )

        latents = self.latents.expand(context.shape[0], -1, -1)
        for layer in self.layers:
            latents = layer(latents, context, context_mask)
        return self.output_norm(latents)
