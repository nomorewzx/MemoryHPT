import torch

from egomimic.models.hpt_nets import ResNet


def test_frozen_resnet_backbone_keeps_batchnorm_eval_and_projection_trainable():
    encoder = ResNet(
        output_dim=32,
        weights=None,
        resnet_model="resnet18",
        freeze_backbone=True,
    )

    encoder.train()

    assert not encoder.net.training
    assert encoder.proj.training
    assert all(not parameter.requires_grad for parameter in encoder.net.parameters())
    assert all(parameter.requires_grad for parameter in encoder.proj.parameters())

    output = encoder(torch.randn(1, 1, 1, 3, 64, 64))
    output.sum().backward()

    assert all(parameter.grad is None for parameter in encoder.net.parameters())
    assert all(parameter.grad is not None for parameter in encoder.proj.parameters())
