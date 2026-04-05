from typing import Callable, Literal, Any

import torch
from torch import Tensor
from flow_matching.path import ProbPath, MixtureDiscreteProbPath
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.loss import MixturePathGeneralizedKL

from .abc import FlowMatchingABC, FlowModel, FlowModelExtras


class DiscreteFlowMatching(FlowMatchingABC):
    """Flow matching utilities for discrete token/state spaces.

    Supports flow matching on discrete vocabularies (e.g., text tokens,
    quantized audio codecs). Uses mixture probability paths and
    generalized KL divergence loss.

    Args:
        vocab_size: Size of the vocabulary (number of discrete tokens)
        path: Probability path for discrete variables
        solver_factory: Euler solver factory for discrete ODE
        source_distribution: Source type ("uniform" or "mask" token)
        sample_verbose: Whether to print progress during sampling
    """

    def __init__(
        self,
        vocab_size: int,
        path: ProbPath = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=2.)),
        solver_factory: Callable[..., MixtureDiscreteEulerSolver] = MixtureDiscreteEulerSolver,
        source_distribution: Literal["uniform", "mask"] = "uniform",
        sample_verbose: bool = False,
        eps: float = 1e-3,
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

        self.loss_fn = MixturePathGeneralizedKL(self.path)
        self.sample_verbose = sample_verbose

        # Avoid t=1 endpoint where some discrete-path terms can become unstable.
        self._eps = eps

    def create_x_0_as(self, x_1: Tensor) -> Tensor:
        """Create source tokens matching the shape of x_1.

        Args:
            x_1: Target tokens

        Returns:
            Source tokens with same shape as x_1
                - If source_distribution="uniform": random tokens from vocabulary
                - If source_distribution="mask": all tokens set to mask token ID (vocab_size)
        """
        # Build source tokens either from uniform vocabulary sampling or mask token.
        match self.source_distribution:
            case "uniform":
                return torch.randint_like(x_1, high=self.vocab_size, dtype=torch.long)
            case "mask":
                # "mask" uses vocab_size as a dedicated mask token id.
                # Model vocabulary size must be vocab_size + 1 to accommodate this.
                return torch.zeros_like(x_1, dtype=torch.long) + self.vocab_size

    def compute_loss(
        self,
        model: FlowModel,
        x_1: Tensor,
        x_0: Tensor | None = None,
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Compute flow matching loss for discrete space.

        Uses generalized KL divergence between model predictions and
        the probability path target.

        Args:
            model: Flow model predicting logits over vocabulary
            x_1: Target tokens (long tensor)
            x_0: Source tokens (optional, sampled if None)
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Scalar loss tensor
        """
        # If x_0 is omitted, generate from configured source distribution.
        if x_0 is None:
            x_0 = self.create_x_0_as(x_1)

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
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Sample discrete tokens from target distribution.

        Integrates the discrete flow ODE from source to target using
        Euler method on probability distributions.

        Args:
            model: Flow model predicting logits over vocabulary
            x_0: Source tokens (long tensor)
            n_cols: Number of time columns in integration grid
            nfe: Number of function evaluations
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Generated tokens from target distribution
        """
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
