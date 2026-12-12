import torch
import torch.nn as nn

from egomimic.models.fm_policy import FMPolicy


class _ConditionedVelocity(nn.Module):
    def forward(self, x_t, time, global_cond):
        scale = global_cond.mean(dim=tuple(range(1, global_cond.ndim)))
        return x_t * 0.0 + scale[:, None, None]


def test_fm_per_sample_loss_reuses_noise_and_time() -> None:
    policy = FMPolicy(
        model=_ConditionedVelocity(),
        action_horizon=3,
        infer_ac_dims={"test": 2},
        time_dist="uniform",
    )
    data = {"action": torch.zeros(2, 3, 2)}
    cond_a = torch.zeros(2, 1, 4)
    cond_b = torch.ones(2, 1, 4)
    loss_a, state = policy.compute_per_sample_loss(cond_a, data)
    loss_a_repeat, _ = policy.compute_per_sample_loss(
        cond_a, data, training_state=state
    )
    loss_b, _ = policy.compute_per_sample_loss(
        cond_b, data, training_state=state
    )
    torch.testing.assert_close(loss_a, loss_a_repeat)
    assert torch.all(loss_b != loss_a)
