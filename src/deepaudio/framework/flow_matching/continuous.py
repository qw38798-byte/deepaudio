from typing import Callable, Literal

import torch
from torch import nn, Tensor
from flow_matching.path import ProbPath, CondOTProbPath
from flow_matching.solver import ODESolver

from .abc import FlowMatchingABC, FlowModel, FlowModelExtras


class ContinuousFlowMatching(FlowMatchingABC):
    """Flow matching utilities for continuous state spaces.

    Supports OT (Optimal Transport) paths for continuous variables like
    audio waveforms, images, or latent embeddings.

    Args:
        path: Probability path (default: OT path)
        solver_factory: ODE solver factory
        source_distribution: Source distribution type ("uniform" or "gaussian")
    """

    def __init__(
        self,
        path: ProbPath = CondOTProbPath(),
        solver_factory: Callable[[nn.Module], ODESolver] = ODESolver,
        source_distribution: Literal["uniform", "gaussian"] | None = "gaussian",
    ):
        super().__init__(
            path=path,
            solver_factory=solver_factory,
        )

        self.path: CondOTProbPath
        self.solver_factory: Callable[[nn.Module], ODESolver]
        if source_distribution not in ("uniform", "gaussian"):
            raise ValueError(
                f"Unsupported source_distribution={source_distribution!r}. "
                "Expected one of: 'uniform', 'gaussian'."
            )
        self.source_distribution: Literal["uniform", "gaussian"] = source_distribution

    def create_x_0_as(self, x_1: Tensor) -> Tensor:
        """Create source distribution samples matching the shape of x_1.

        Samples from either uniform [0, 1] or standard normal distribution
        based on configured source_distribution.

        Args:
            x_1: Target samples

        Returns:
            Source samples with same shape/device as x_1
        """
        match self.source_distribution:
            case "uniform":
                return torch.rand_like(x_1)
            case "gaussian":
                return torch.randn_like(x_1)

    def compute_loss(
        self,
        model: FlowModel,
        x_1: Tensor,
        x_0: Tensor | None = None,
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Compute flow matching loss for continuous space.

        Loss = MSE(model(v_t), dx_t) where v_t is the interpolated state
        and dx_t is the velocity from the probability path.

        Args:
            model: Flow model predicting velocity field
            x_1: Target distribution samples
            x_0: Source samples (optional, sampled if None)
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Scalar loss tensor
        """
        # If caller does not provide x_0, sample it from configured source distribution.
        if x_0 is None:
            x_0 = self.create_x_0_as(x_1)

        # Sample a per-example time scalar in [0, 1].
        t = torch.rand(x_1.shape[0]).to(x_1.device)
        path_sample = self.path.sample(x_0=x_0, x_1=x_1, t=t)
        prediction = model(path_sample.x_t, path_sample.t, **model_extras)
        target = path_sample.dx_t
        loss = nn.functional.mse_loss(prediction, target)
        return loss

    @torch.no_grad()
    def sample(
        self,
        model: FlowModel,
        x_0: Tensor,
        n_cols: int = 10,
        nfe: int = 20,
        verbose: bool = False,
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Sample from target distribution using ODE integration.

        Integrates the flow ODE from t=0 (source) to t=1 (target) using
        the learned velocity field.

        Args:
            model: Flow model predicting velocity field
            x_0: Source distribution samples
            n_cols: Number of time columns in evaluation grid
            nfe: Number of function evaluations (integration steps)
            verbose: Whether to print progress during sampling (unused in continuous)
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Generated samples from target distribution
        """
        # Uniform evaluation grid from source (t=0) to target (t=1).
        solver = self.solver_factory(model)
        time_grid = torch.linspace(0, 1, n_cols).to(x_0.device)

        sol = solver.sample(
            x_init=x_0,
            method="midpoint",
            step_size=1 / nfe,
            time_grid=time_grid,
            return_intermediates=True,
            **model_extras
        )
        return sol
