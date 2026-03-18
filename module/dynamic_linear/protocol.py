from typing import Protocol

from torch import Tensor


class Router(Protocol):
    num_experts: int
    def forward(self, *args, **kwargs) -> Tensor: ...