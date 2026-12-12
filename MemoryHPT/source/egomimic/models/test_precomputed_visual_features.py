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


def test_loads_only_requested_backbone_from_policy_checkpoint(tmp_path):
    source = CachedResNet18Encoder(output_dim=32, weights=None)
    with torch.no_grad():
        for parameter in source.net.parameters():
            parameter.fill_(0.125)
        source.proj.weight.fill_(0.75)

    prefix = "nets.policy.encoders.front_img_1.net."
    checkpoint_path = tmp_path / "policy.ckpt"
    torch.save(
        {
            "state_dict": {
                f"{prefix}{key}": value
                for key, value in source.net.state_dict().items()
            }
        },
        checkpoint_path,
    )

    torch.manual_seed(7)
    loaded = CachedResNet18Encoder(
        output_dim=32,
        weights=None,
        backbone_checkpoint_path=str(checkpoint_path),
        backbone_state_prefix=prefix,
    )

    for key, value in source.net.state_dict().items():
        torch.testing.assert_close(loaded.net.state_dict()[key], value)
    assert not torch.equal(loaded.proj.weight, source.proj.weight)
