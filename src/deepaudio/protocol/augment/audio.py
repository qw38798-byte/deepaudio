from typing import Protocol

from torch import Tensor


class AudioAugment(Protocol):
    def __call__(self, waveform: Tensor) -> Tensor: ...