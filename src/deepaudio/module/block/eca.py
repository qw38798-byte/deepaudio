import math
from abc import ABC, abstractmethod

from torch import Tensor, nn

from ..wrapper import avg_pool_nd, adaptive_avg_pool_nd
from einops import rearrange


def eca_kernel_size(channels: int, beta: int = 1, gamma: int = 2) -> int:
    if channels <= 0:
        raise ValueError(f"`channels` must be positive, got {channels}.")
    if gamma <= 0:
        raise ValueError(f"`gamma` must be positive, got {gamma}.")
    kernel_size = (int(math.log2(channels)) + beta) // gamma
    if kernel_size < 1:
        kernel_size = 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


class BaseEfficientChannelAttention(nn.Module, ABC):
    """Efficient Channel Attention block with SE-aligned API style."""

    def __init__(
        self,
        channels: int,
        *,
        pool_size: int | None = None,
        beta: int = 1,
        gamma: int = 2,
        bias: bool = True,
    ) -> None:
        super().__init__()

        kernel_size = eca_kernel_size(channels, beta=beta, gamma=gamma)

        self.channels = channels
        self.pool_size = pool_size
        if pool_size is None:
            self.pool = adaptive_avg_pool_nd(self.dims, 1)
        else:
            self.pool = avg_pool_nd(
                self.dims,
                kernel_size=pool_size,
                stride=pool_size,
            )

        # Channel-local interaction on pooled descriptor, shape: (B, 1, C).
        self.channel_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=bias,
        )
        self.gate_act = nn.Sigmoid()

    @property
    @abstractmethod
    def dims(self) -> int:
        ...

    def forward(self, x: Tensor) -> Tensor:
        pooled = self.pool(x)
        B, spatial_shape = pooled.shape[0], pooled.shape[2:]
        descriptor = pooled.flatten(2)  # (B, C, 1...) -> (B, C, 1)
        descriptor = descriptor.transpose(1, 2)  # (B, 1, C)

        if self.pool_size is not None:
            # descriptor shape: (B, K, C)
            descriptor = descriptor.reshape(-1, 1, descriptor.size(-1))
            # descriptor shape: (B * K, 1, C)

        gate = self.channel_conv(descriptor)
        gate = self.gate_act(gate)

        if self.pool_size is None:
            # gate: (B, C, 1)
            gate = gate.transpose(1, 2)
            gate = gate.reshape(*gate.shape, *([1] * (self.dims - 1)))  # (B, C, 1, ..., 1)
        else:
            # gate: (B * K, C, 1)
            gate = gate.reshape(B, *spatial_shape, self.channels)
            # gate: (B, C, ...)
            gate = rearrange(gate, "b ... c -> b c ...")
            gate = nn.functional.interpolate(
                gate,
                size=x.shape[2:],
            )

        y = x * gate
        return y


class EfficientChannelAttention1d(BaseEfficientChannelAttention):
    @property
    def dims(self) -> int:
        return 1


class EfficientChannelAttention2d(BaseEfficientChannelAttention):
    @property
    def dims(self) -> int:
        return 2
