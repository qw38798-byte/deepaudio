from typing import Callable

import torch
from torch import nn, Tensor

from .types import CriterionType
from .registry import CriterionRegistry

LOSS_FN = Callable[[Tensor, Tensor], Tensor]


@CriterionRegistry.register(CriterionType.LOG_MAG)
class LogMagLoss(nn.Module):
    def __init__(
        self,
        eps: float = 1e-5,
        loss_fn: Callable[[Tensor, Tensor], Tensor] = nn.functional.l1_loss
    ):
        """ For either complex spectrogram or mel spectrogram.

        Loss(log_|x|, log_|y|) or Loss(log_x, log_y)
        """
        super().__init__()
        self.eps = eps
        self.loss_fn = loss_fn

    def forward(self, input: Tensor, target: Tensor):
        if torch.is_complex(input):
            input = input.abs()
            target = target.abs()

        input = input.clamp(self.eps).log10()
        target = target.clamp(self.eps).log10()
        return self.loss_fn(input, target)


@CriterionRegistry.register(CriterionType.COMPLEX)
class ComplexLoss(nn.Module):
    def __init__(
        self,
        loss_fn: Callable[[Tensor, Tensor], Tensor] = nn.functional.l1_loss
    ):
        """
        Only for complex spectrogram

        Loss(x.real, y.real) + Loss(x.imag + y.imag)
        """
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, input: Tensor, target: Tensor):
        real_loss = self.loss_fn(input.real, target.real)
        imag_loss = self.loss_fn(input.imag, target.imag)
        return real_loss + imag_loss


@CriterionRegistry.register(CriterionType.L1)
class L1Loss(nn.L1Loss):
    ...


@CriterionRegistry.register(CriterionType.L2)
class L2Loss(nn.MSELoss):
    ...
# EOF