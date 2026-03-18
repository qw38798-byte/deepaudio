from typing import Callable, Any, TypeAlias, Protocol

from torch import Tensor, nn
from flow_matching.path import ProbPath
from flow_matching.solver import Solver


X_t: TypeAlias = Tensor
T: TypeAlias = Tensor


class FlowModel(Protocol):
    """Callable model contract used by flow-matching trainers.

    Implementations take state x_t, time t, and optional keyword extras,
    and return a Tensor prediction in the same batch context.
    """

    def __call__(self, x: X_t, t: T, **model_extras: Any) -> Tensor: ...


class FlowMatchingABC(nn.Module):
    """Base abstraction shared by continuous/discrete flow-matching helpers."""

    def __init__(
        self,
        path: ProbPath,
        solver_factory: Callable[[nn.Module], Solver],
    ):
        super().__init__()
        self.path = path
        self.solver_factory = solver_factory

    def create_x_0(self, x_1: Tensor) -> Tensor: ...

    def sample(
        self,
        model: FlowModel,
        x_0: Tensor,
        n_cols: int = 10,
        nfe: int = 20,
        **model_extras: Any,
    ) -> Tensor: ...

    def compute_loss(
        self,
        model: FlowModel,
        x_1: Tensor,
        x_0: Tensor | None = None,
        **model_extras: Any,
    ) -> Tensor:
        # Subclasses compute task-specific objective from model outputs.
        ...
# EOF
