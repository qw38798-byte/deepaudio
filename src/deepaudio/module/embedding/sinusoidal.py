import math
from typing import overload

import torch
from torch import nn, Tensor


class SinusoidalEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        max_len: int = 10000,
        learnable: bool = False,
        channel_last: bool = True
    ):
        super().__init__()
        self.hidden_size = hidden_size
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_size, 2) * (-math.log(10000.0) / hidden_size))
        pe = torch.zeros(max_len, hidden_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        if learnable:
            self.embedding = nn.Parameter(pe)
        else:
            self.embedding = nn.Buffer(pe)

        self.channel_last = channel_last

    @overload
    def forward(self, x: Tensor):
        ...

    @overload
    def forward(self, length: int):
        ...

    def forward(self, x):
        if isinstance(x, Tensor):
            assert x.ndim == 3
            if self.channel_last:
                assert x.size(-1) == self.hidden_size
                pe = self.embedding[:x.size(1)] # T, D
            else:
                assert x.size(1) == self.hidden_size
                pe = self.embedding[:x.size(-1)].mT # D, T
            return pe[None].expand_as(x)
        else:
            return self.embedding[:x]
# EOF
