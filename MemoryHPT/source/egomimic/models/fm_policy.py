from typing import Tuple

import torch
from overrides import override

from egomimic.models.denoising_nets import ConditionalUnet1D
from egomimic.models.denoising_policy import DenoisingPolicy


class FMPolicy(DenoisingPolicy):
    """
    A diffusion-based policy head.

    Args:
        model (ConditionalUnet1D): The model used for prediction.
        noise_scheduler: The noise scheduler used for the diffusion process.
        action_horizon (int): The number of time steps in the action horizon.
        output_dim (int): The dimension of the output.
        num_inference_steps (int, optional): The number of inference steps.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        model: ConditionalUnet1D,
        action_horizon,
        infer_ac_dims,
        num_inference_steps=None,
        **kwargs,
    ):
        super().__init__(
            model, action_horizon, infer_ac_dims, num_inference_steps, **kwargs
        )
        self.time_dist = kwargs.get("time_dist", "beta")

    def step(self, x_t, t, global_cond):
        if len(t.shape) != 1:
            t = torch.tensor([t], device=global_cond.device)
        v_t = self.model(x_t, t, global_cond)
        return x_t + self.dt * v_t, t + self.dt

    @override
    def inference(self, noise, global_cond, generator=None) -> torch.Tensor:
        self.dt = -1.0 / self.num_inference_steps
        x_t = noise
        time = torch.ones((len(global_cond)), device=global_cond.device)
        while time[0] >= -self.dt / 2:
            x_t, time = self.step(x_t, time, global_cond)
        return x_t

    @override
    def predict(self, actions, global_cond) -> Tuple[torch.Tensor, torch.Tensor]:
        state = self.sample_training_state(actions)
        return self.predict_with_training_state(actions, global_cond, state)

    def sample_training_state(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample the noise and time shared by an A/B ranking pair."""
        noise = torch.randn(actions.shape, device=actions.device)
        batch_shape = (actions.shape[0],)
        if self.time_dist == "beta":
            a, b = 1.5, 1.0
            time = torch.distributions.Beta(a, b).sample(batch_shape).to(actions.device)
        elif self.time_dist == "uniform":
            time = (
                torch.distributions.Uniform(0, 1).sample(batch_shape).to(actions.device)
            )
        else:
            raise ValueError(f"Unsupported flow-matching time distribution: {self.time_dist}")
        time = time * 0.999 + 0.001
        return noise, time

    def predict_with_training_state(
        self,
        actions: torch.Tensor,
        global_cond: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        noise, time = state
        if noise.shape != actions.shape or time.shape != (actions.shape[0],):
            raise ValueError(
                f"Invalid shared FM state: actions={tuple(actions.shape)} "
                f"noise={tuple(noise.shape)} time={tuple(time.shape)}"
            )
        time_expanded = time.unsqueeze(-1).unsqueeze(-1)
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        v_t = self.model(x_t, time, global_cond)

        target = u_t
        pred = v_t
        return pred, target

    def compute_per_sample_loss(
        self,
        global_cond: torch.Tensor,
        data: dict,
        *,
        training_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Compute row-wise FM loss, optionally reusing an exact noise/time draw."""
        actions, global_cond = self.preprocess_compute_loss(global_cond, data)
        state = training_state or self.sample_training_state(actions)
        pred, target = self.predict_with_training_state(actions, global_cond, state)
        return self.loss_per_sample(pred, target), state
