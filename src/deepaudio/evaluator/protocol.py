from typing import Protocol, Dict, Tuple

from torch import Tensor


class Evaluator(Protocol):
    verbose: bool
    def forward(
        self,
        input: Tensor,
        target: Tensor
    ) -> Dict[str, Tuple[Tensor, Dict[str, Tensor]]] | Dict[str, Tensor]:
        ...
# EOF