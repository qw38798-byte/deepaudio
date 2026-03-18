from torch import nn, Tensor


class Projection(nn.Sequential):
    def __init__(self, hidden_size: int):
        super().__init__(
            nn.LazyLinear(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x)