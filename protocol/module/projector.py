from torch import Tensor

from .base import Module


class Projector(Module):
    def forward(self, x: Tensor) -> Tensor:
        ...
