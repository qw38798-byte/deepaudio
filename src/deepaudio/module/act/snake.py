import torch
from torch import nn, Tensor


# Scripting this brings model speed up 1.4x
@torch.jit.script
def snake(x: Tensor, alpha: Tensor, eps: float = 1e-9):
    # x + sin^2 ax / a = x + (1/2a) * (1 - cos(2ax))
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + eps).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    @torch.autocast("cuda", enabled=False)
    def forward(self, x: Tensor) -> Tensor:
        return snake(x, self.alpha)
# EOF