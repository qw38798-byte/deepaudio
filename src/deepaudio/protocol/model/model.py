from enum import StrEnum, auto
from typing import Any, Optional, TypeVar, Literal

from ..module import Module

T = TypeVar("T", bound=Any, covariant=True)


class Model(Module[T]):
    versions: Optional[
        dict[
            str,
            dict[
                Literal["config", "checkpoint_path"],
                Any
            ]
        ]
    ]


class ModelName(StrEnum):
    DYNACODEC: str = auto()
    DYNASEP: str = auto()



# EOF
