import math
from torch import nn, Tensor
from dataclasses import dataclass
from einops import rearrange
from .utils import ConvConfig, conv_nd
from ..wrapper import adaptive_avg_pool_nd
from ..act import ActType, Act


@dataclass
class ECAConfig:
    dims: int
    channels: int
    beta: int = 1
    gamma: int = 2


def eca_kernel_size(channels: int,  beta: int = 1, gamma: int = 2):
    kernel_size = (int(math.log2(channels)) + beta) // gamma
    if kernel_size % 2 == 0:
        # f"ECA kernel size must be odd, got channels={self.channels}"
        kernel_size += 1
    return kernel_size


class ECA(nn.Module):
    def __init__(self, config: ECAConfig):
        super().__init__()
        kernel_size = eca_kernel_size(config.channels, config.beta, config.gamma)
        self.pool = adaptive_avg_pool_nd(config.dims, 1)
        self.attn = nn.Sequential(
            # Use convolution to model local dependencies in channel dimension
            conv_nd(ConvConfig(
                1, 1, 1,
                kernel_size=kernel_size,
                bias=False  # No bias
            )),
            Act(ActType.SIGMOID)
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.pool(x)
        y = rearrange(y, "b c ... -> b 1 c")
        attn = self.attn(y) # (b 1 c)
        attn: Tensor = rearrange(attn, "b 1 c -> b c")
        attn = attn.view(*attn.shape, *([1]*(x.ndim - 2))) # b c ...
        return x * attn # b c ...
# EOF