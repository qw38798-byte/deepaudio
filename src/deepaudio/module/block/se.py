from abc import ABC, abstractmethod

from torch import Tensor, nn

from ..act import ActType, Act
from ..wrapper import adaptive_avg_pool_nd, avg_pool_nd


class BaseSqueezeExcitation(nn.Module, ABC):
    def __init__(
        self,
        channels: int,
        *,
        reduction: int = 4,
        pool_size: int | None = None,
        bias: bool = True,
        act_type: ActType = ActType.RELU,
    ) -> None:
        super().__init__()

        assert channels % reduction == 0

        hidden_channels = channels // reduction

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

        conv_cls = self.conv_cls
        self.attn = nn.Sequential(
            conv_cls(channels, hidden_channels, kernel_size=1, bias=bias),
            Act(act_type),
            conv_cls(hidden_channels, channels, kernel_size=1, bias=bias),
            nn.Sigmoid(),
        )

    @property
    @abstractmethod
    def conv_cls(self) -> type[nn.Module]:
        ...

    @property
    @abstractmethod
    def dims(self) -> int:
        ...

    def forward(self, x: Tensor) -> Tensor:
        gate = self.attn(self.pool(x))
        if self.pool_size is not None:
            gate = nn.functional.interpolate(gate, size=x.shape[2:])
        return x * gate


class SqueezeExcitation1d(BaseSqueezeExcitation):
    @property
    def conv_cls(self) -> type[nn.Module]:
        return nn.Conv1d

    @property
    def dims(self) -> int:
        return 1


class SqueezeExcitation2d(BaseSqueezeExcitation):
    @property
    def conv_cls(self) -> type[nn.Module]:
        return nn.Conv2d

    @property
    def dims(self) -> int:
        return 2
