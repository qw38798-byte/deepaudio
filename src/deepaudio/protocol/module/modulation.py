from torch import Tensor

from .base import Module


class Modulation(Module):
    def forward(self, hidden_state: Tensor, condition: Tensor) -> Tensor:
        ...
