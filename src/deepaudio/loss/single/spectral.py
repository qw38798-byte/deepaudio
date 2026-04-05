from typing import Callable

import torch
from torch import nn, Tensor

from deepaudio.protocol.loss import SingleLossType

from ..utils.registry import SingleLossRegistry


@SingleLossRegistry.register(SingleLossType.LOG_MAG)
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


@SingleLossRegistry.register(SingleLossType.COMPRESSED_SP)
class CompressedSpLoss(nn.Module):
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
        assert torch.is_complex(input) and torch.is_complex(target)
        input_mag, input_cos, input_sin = self._complex_to_mag_and_phase(input)
        target_mag, target_cos, target_sin = self._complex_to_mag_and_phase(target)

        input_mag_compressed = input_mag ** 0.3
        target_mag_compressed = target_mag ** 0.3

        loss_mag = self.loss_fn(input_mag_compressed, target_mag_compressed)
        loss_real = self.loss_fn(input_cos * input_mag_compressed, target_cos * target_mag_compressed)
        loss_imag = self.loss_fn(input_sin * input_mag_compressed, target_sin * target_mag_compressed)
        return loss_mag + loss_real + loss_imag

    @staticmethod
    def _complex_to_mag_and_phase(spectrum: Tensor):
        mag = spectrum.abs().clamp(1e-8)
        cos = spectrum.real / mag
        sin = spectrum.imag / mag
        return mag, cos, sin


@SingleLossRegistry.register(SingleLossType.RMSE)
class RMSELoss(nn.Module):
    def __init__(
        self,
        loss_fn: Callable[[Tensor, Tensor], Tensor] = nn.functional.mse_loss
    ):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, input: Tensor, target: Tensor):
        # If inptut and target are complex, RMSE is equivalent to L1
        assert torch.is_complex(input) and torch.is_complex(target), "If inptut and target are complex, RMSE is equivalent to L1."
        return torch.sqrt(self.loss_fn(input, target))