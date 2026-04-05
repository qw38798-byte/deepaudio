from typing import Callable, Any, TypeAlias, TypedDict

from torch import Tensor, nn
from flow_matching.path import ProbPath
from flow_matching.solver import Solver

from deepaudio.protocol.model import FlowModel


X_t: TypeAlias = Tensor
T: TypeAlias = Tensor


class FlowModelExtras(TypedDict, total=False):
    """Extra arguments passed to flow model forward pass.

    Attributes:
        condition: Conditioning tensor (e.g., text embeddings, audio features)
    """
    condition: Tensor


class FlowMatchingABC(nn.Module):
    """Base abstraction shared by continuous/discrete flow-matching helpers.

    This class provides a unified interface for flow matching across different
    state spaces (continuous vs discrete). Subclasses implement space-specific
    logic for source distribution sampling, loss computation, and sampling.

    Args:
        path: Probability path defining interpolation between source and target
        solver_factory: Callable that creates a solver for the flow ODE
    """

    def __init__(
        self,
        path: ProbPath,
        solver_factory: Callable[[nn.Module], Solver],
    ):
        super().__init__()
        self.path = path
        self.solver_factory = solver_factory

    def create_x_0_as(self, x_1: Tensor) -> Tensor:
        """Create source distribution samples matching the shape of x_1.

        Args:
            x_1: Target distribution samples

        Returns:
            Source distribution samples with same shape as x_1
        """
        ...

    def sample(
        self,
        model: FlowModel,
        x_0: Tensor,
        n_cols: int = 10,
        nfe: int = 20,
        verbose: bool = False,
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Sample from target distribution by integrating the flow ODE.

        Args:
            model: Flow model that predicts velocity field
            x_0: Source distribution samples
            n_cols: Number of time columns for discrete solver
            nfe: Number of function evaluations (integration steps)
            verbose: Whether to print progress during sampling
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Generated samples from target distribution
        """
        ...

    def compute_loss(
        self,
        model: FlowModel,
        x_1: Tensor,
        x_0: Tensor | None = None,
        **model_extras: FlowModelExtras,
    ) -> Tensor:
        """Compute flow matching loss.

        Args:
            model: Flow model that predicts velocity field
            x_1: Target distribution samples
            x_0: Source distribution samples (optional, sampled if None)
            **model_extras: Additional model inputs (e.g., condition tensor)

        Returns:
            Scalar loss tensor
        """
        ...  # Subclasses compute task-specific objective from model outputs.
# EOF
