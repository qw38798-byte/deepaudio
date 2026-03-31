from typing import Dict, Tuple, Protocol

from torch import Tensor


class MonitorLoss(Protocol):
    @property
    def monitor(self) -> Dict[str, Tensor]:
        """
        Return loss monitor including scale and weight for logging

        Returns:
            Dict[str, Tensor]: _description_
        """
        ...


class SingleLoss(Protocol):
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        ...


class MultipleLoss(MonitorLoss):
    def forward(self, input: Tensor, target: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        ...

    @property
    def all_monitors(self) -> Dict[str, Tensor]:
        ...
# EOF