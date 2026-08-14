import torch

from egomimic.models.precomputed_visual_features import CachedResNet18Encoder


def test_cached_and_raw_paths_are_equivalent_and_backbone_stays_frozen():
    encoder = CachedResNet18Encoder(output_dim=32, weights=None)
    encoder.train()

    assert not encoder.net.training
    assert all(not parameter.requires_grad for parameter in encoder.net.parameters())
    assert all(parameter.requires_grad for parameter in encoder.proj.parameters())

    raw = torch.rand(2, 1, 1, 3, 64, 64)
    with torch.no_grad():
        cached = encoder.extract_backbone_features(raw[:, 0, 0])
        cached = cached[:, None, None]
        raw_output = encoder(raw)
        cached_output = encoder(cached)

    torch.testing.assert_close(raw_output, cached_output)
    assert raw_output.shape == (2, 1, 1, 4, 32)

    encoder(cached).sum().backward()
    assert all(parameter.grad is None for parameter in encoder.net.parameters())
    assert all(parameter.grad is not None for parameter in encoder.proj.parameters())
