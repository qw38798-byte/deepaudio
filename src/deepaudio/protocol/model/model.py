from enum import StrEnum, auto
from typing import Any, TypeVar

from ..module import Module

T = TypeVar("T", bound=Any, covariant=True)


class Model(Module[T]):
    @classmethod
    def from_version(
        cls,
        version: str
    ) -> 'Model':
        ...


class AudioModel(Model[T]):
    num_channels: int
    sample_rate: int


class ModelName(StrEnum):
    DYNACODEC: str = auto()
    DYNASEP: str = auto()

# EOF
