from typing import Protocol

from torch import Tensor


class Projector(Protocol):
    def forward(self, x: Tensor) -> Tensor:
        """
        _summary_

        Args:
            x (Tensor): (batch_size, ..., in_features)

        Returns:
            Tensor: (batch_size, ..., out_features)
        """
        ...