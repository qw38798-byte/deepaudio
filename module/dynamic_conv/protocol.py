from typing import Protocol, TypeAlias

from torch import Tensor


IntOrPair: TypeAlias = int | tuple[int, int]
OptionalIntOrPair: TypeAlias = int | tuple[int, int] | None


def to_pair(value: IntOrPair) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return (value, value)


def to_optional_pair(value: OptionalIntOrPair) -> tuple[int, int] | None:
    if value is None:
        return None
    return to_pair(value)


class DynamicConv(Protocol):
    def forward(self, x: Tensor) -> Tensor: ...
    def manual_forward(self, x: Tensor, attn_weights: Tensor) -> Tensor: ...
