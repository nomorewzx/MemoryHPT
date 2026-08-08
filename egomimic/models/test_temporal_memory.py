import pytest
import torch

from egomimic.models.hpt_nets import TinyConvImageEncoder
from egomimic.models.temporal_memory import TemporalMemory


def test_tiny_image_encoder_preserves_time_and_view_axes() -> None:
    encoder = TinyConvImageEncoder(output_dim=32)
    images = torch.randn(2, 4, 1, 3, 32, 32)

    encoded = encoder(images)

    assert encoded.shape == (2, 4, 1, 16, 32)


def test_temporal_memory_compresses_masked_modalities() -> None:
    memory = TemporalMemory(
        embed_dim=32,
        history_horizon=4,
        num_memory_tokens=3,
        num_layers=2,
        num_heads=4,
        dim_head=8,
        dropout=0.0,
        max_modalities=4,
    )
    tokens = [
        torch.randn(2, 4, 5, 32),
        torch.randn(2, 4, 2, 32),
    ]
    masks = [
        torch.tensor(
            [[False, False, True, True], [True, True, True, True]]
        ),
        torch.tensor(
            [[False, False, False, True], [False, True, True, True]]
        ),
    ]

    output = memory(tokens, masks)

    assert output.shape == (2, 3, 32)
    assert torch.isfinite(output).all()


def test_temporal_memory_rejects_fully_masked_sample() -> None:
    memory = TemporalMemory(
        embed_dim=16,
        history_horizon=2,
        num_memory_tokens=2,
        num_layers=1,
        num_heads=2,
        dim_head=8,
    )

    with pytest.raises(ValueError, match="at least one valid"):
        memory(
            [torch.randn(1, 2, 1, 16)],
            [torch.zeros(1, 2, dtype=torch.bool)],
        )
