from abc import ABC, abstractmethod
from enum import StrEnum, auto

import torch
from torch import Tensor


class SkipMode(StrEnum):
    NONE = auto()
    ADD = auto()
    CONCAT = auto()


class SkipConnectionMixin(ABC):
    @property
    @abstractmethod
    def skip_mode(self) -> SkipMode:
        ...

    def merge_skip(self, x: Tensor, skip_tensor: Tensor | None) -> Tensor:
        if skip_tensor is None:
            return x

        match self.skip_mode:
            case SkipMode.NONE:
                return x
            case SkipMode.ADD:
                return x + skip_tensor
            case SkipMode.CONCAT:
                return torch.cat([x, skip_tensor], dim=1)
            case _:
                raise ValueError(f"Unsupported skip mode: {self.skip_mode}.")

    def skip_out_channels(self, channels: int) -> int:
        match self.skip_mode:
            case SkipMode.NONE | SkipMode.ADD:
                return channels
            case SkipMode.CONCAT:
                return channels * 2
            case _:
                raise ValueError(f"Unsupported skip mode: {self.skip_mode}.")
