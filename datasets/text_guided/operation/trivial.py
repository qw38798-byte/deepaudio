import random
import torch

from .abc import Operation
from ..registry import OperationRegistry
from ..types import OPERATION


# @OperationRegistry.register(OPERATION.REMAIN)
# class Remain(Operation):
#     _SCHEMA = {
#         'format': '{op}',
#         'params': [],
#     }

#     _DESCS = [
#         "do nothing",
#         "leave it unchanged",
#         "keep it as is",
#         "do not process it",
#         "skip processing for it",
#     ]

#     @classmethod
#     def from_standard_str(cls, standard_instruction: str):
#         params = cls._parse_standard_instruction(standard_instruction)
#         return cls()

#     def to_standard_str(self) -> str:
#         return f'{self.name}'

#     def to_natural_str(self) -> str:
#         return random.choice(self._DESCS)

#     def apply_(self, waveform: torch.Tensor) -> torch.Tensor:
#         return waveform


@OperationRegistry.register(OPERATION.REMOVE)
class Remove(Operation):  # 直接继承WaveformOperation而不是Remain
    """Concrete operation for removing/silencing audio."""
    _SCHEMA = {
        'format': '{op}',
        'params': [],
    }

    _DESCS = [
        "remove the sound",
        "set it to silence",
        "make it silent",
        "delete it",
        "clear it",
        "mute it",
    ]

    @classmethod
    def from_standard_str(cls, standard_instruction: str):
        params = cls._parse_standard_instruction(standard_instruction)
        return cls()

    def to_standard_str(self) -> str:
        return f'{self.name}'

    def to_natural_str(self) -> str:
        return random.choice(self._DESCS)

    def apply_(self, waveform: torch.Tensor) -> torch.Tensor:
        return waveform.fill_(0.)