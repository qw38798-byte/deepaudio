from typing import Callable

import torch
from torch import nn, Tensor

from deepaudio.protocol.loss import SingleLossType

from ..utils.registry import SingleLossRegistry


class _EuclideanLoss(nn.Module):
    def __init__(self, loss_fn: Callable[[Tensor, Tensor], Tensor]):
        super().__init__()
        self.loss_fn = staticmethod(loss_fn)

    def _forward_complex(self, input: Tensor, target: Tensor):
        real_loss = self.loss_fn(input.real, target.real)
        imag_loss = self.loss_fn(input.imag, target.imag)
        return real_loss + imag_loss

    def forward(self, input: Tensor, target: Tensor):
        if torch.is_complex(input):
            return self._forward_complex(input, target)
        else:
            return self.loss_fn(input, target)


@SingleLossRegistry.register(SingleLossType.L1)
class L1Loss(_EuclideanLoss):
    def __init__(self):
        super().__init__(loss_fn=nn.functional.l1_loss)


@SingleLossRegistry.register(SingleLossType.L2)
class L2Loss(_EuclideanLoss):
    def __init__(self):
        super().__init__(loss_fn=nn.functional.mse_loss)
# EOF