from typing import Any, Optional, TypeVar

from deepaudio.protocol.module import Module

T = TypeVar("T", bound=Any, covariant=True)


class Model(Module[T]):
    Config: Optional[Any]
    default_checkpoint_path: Optional[str]
    config: Optional[T]
