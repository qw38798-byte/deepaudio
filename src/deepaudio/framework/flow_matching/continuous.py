from typing import Callable, Literal, Any

import torch
from torch import nn, Tensor
from flow_matching.path import ProbPath, CondOTProbPath
from flow_matching.solver import ODESolver

from .abc import FlowMatchingABC, FlowModel


class ContinuousFlowMatching(FlowMatchingABC):
    """Flow matching utilities for continuous state spaces."""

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

    def create_x_0(self, x_1):
        # x_0 is sampled from a user-selected source distribution.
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
        **model_extras: Any,
    ) -> Tensor:
        # If caller does not provide x_0, sample it from configured source distribution.
        if x_0 is None:
            x_0 = self.create_x_0(x_1)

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
        time_grid: Tensor = None,
        nfe: int = 20,
        **model_extras: Any,
    ) -> Tensor:
        # Uniform evaluation grid from source (t=0) to target (t=1).
        solver = self.solver_factory(model)
        if time_grid is None:
            time_grid = torch.linspace(0, 1, 10).to(x_0.device)

        sol = solver.sample(
            x_init=x_0,
            method="midpoint",
            step_size=1 / nfe,
            time_grid=time_grid,
            return_intermediates=True,
            **model_extras
        )
        return sol
