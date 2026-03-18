from torch import nn


class Projection(nn.Sequential):
    def __init__(self, hidden_size: int):
        super().__init__(
            nn.LazyLinear(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )