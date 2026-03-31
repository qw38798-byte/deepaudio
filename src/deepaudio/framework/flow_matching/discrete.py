from typing import Callable, Literal, Any

import torch
from torch import Tensor
from flow_matching.path import ProbPath, MixtureDiscreteProbPath
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.loss import MixturePathGeneralizedKL

from .abc import FlowMatchingABC, FlowModel


class DiscreteFlowMatching(FlowMatchingABC):
    """Flow matching utilities for discrete token/state spaces."""

    def __init__(
        self,
        vocab_size: int,
        path: ProbPath = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.)),
        solver_factory: Callable[..., MixtureDiscreteEulerSolver] = MixtureDiscreteEulerSolver,
        source_distribution: Literal["uniform", "mask"] = "uniform",
        sample_verbose: bool = False,
    ):
        super().__init__(
            path=path,
            solver_factory=solver_factory,
        )

        self.vocab_size = vocab_size
        self.path: MixtureDiscreteProbPath
        self.solver_factory: Callable[..., MixtureDiscreteEulerSolver]
        if source_distribution not in ("uniform", "mask"):
            raise ValueError(
                f"Unsupported source_distribution={source_distribution!r}. "
                "Expected one of: 'uniform', 'mask'."
            )
        self.source_distribution: Literal["uniform", "mask"] = source_distribution
        match self.source_distribution:
            case "mask":
                self.added_token = 1
            case _:
                self.added_token = 0

        self.loss_fn = MixturePathGeneralizedKL(self.path)
        self.sample_verbose = sample_verbose

        # Avoid t=1 endpoint where some discrete-path terms can become unstable.
        self._eps = 1e-3

    def create_x_0(self, x_1):
        # Build source tokens either from uniform vocabulary sampling or mask token.
        match self.source_distribution:
            case "uniform":
                return torch.randint_like(x_1, high=self.vocab_size, dtype=torch.long)
            case "mask":
                # "mask" uses vocab_size as a dedicated mask token id.
                # Caller/model must support this extra token index.
                return torch.zeros_like(x_1, dtype=torch.long) + self.vocab_size - self.added_token

    def compute_loss(
        self,
        model: FlowModel,
        x_1: Tensor,
        x_0: Tensor | None = None,
        **model_extras: Any,
    ) -> Tensor:
        # If x_0 is omitted, generate from configured source distribution.
        if x_0 is None:
            x_0 = self.create_x_0(x_1)

        # Sample t in [0, 1 - eps) for numerical stability.
        t = torch.rand(x_1.shape[0]).to(x_1.device) * (1 - self._eps)
        path_sample = self.path.sample(x_0=x_0, x_1=x_1, t=t)
        logits = model(x=path_sample.x_t, t=path_sample.t, **model_extras)
        loss = self.loss_fn.forward(
            logits=logits,
            x_1=x_1,
            x_t=path_sample.x_t,
            t=path_sample.t
        )
        return loss

    @torch.no_grad()
    def sample(
        self,
        model: FlowModel,
        x_0: Tensor,
        n_cols: int = 10,
        nfe: int = 64,
        **model_extras: Any,
    ) -> Tensor:
        # Avoid t=1 endpoint by clipping grid upper bound with eps.
        t = torch.linspace(0, 1 - self._eps, n_cols).to(x_0.device)

        # Solver expects probability function p(x_t, t) over vocabulary.
        def _cal_prob(x: Tensor, t: Tensor, **model_extras: Any) -> Tensor:
            prob = model(x=x, t=t, **model_extras).softmax(dim=-1)
            return prob

        solver = self.solver_factory(
            _cal_prob,
            path=self.path,
            vocabulary_size=self.vocab_size,
        )

        sol = solver.sample(
            x_init=x_0,
            step_size=1 / nfe,
            time_grid=t,
            return_intermediates=True,
            verbose=self.sample_verbose,
            **model_extras
        )
        return sol
# EOF
