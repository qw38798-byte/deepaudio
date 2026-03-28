import torch
from torch import nn, Tensor
from einops import rearrange

from .projector import Projector, ExpertType


class Mixer(nn.Module):
    def __init__(
        self,
        num_channels: int,
        num_tokens: int,
        token_expansion: int = 4,
        channel_expansion: int = 4,
        **projector_kwargs
    ):
        super().__init__()

        self.token_mixer = Projector.from_kwargs(
            in_features=num_tokens,
            out_features=num_tokens,
            expert_type=ExpertType.FFN,
            dim_feedforward=num_tokens * token_expansion,
            **projector_kwargs
        )
        self.token_scale = nn.Parameter(torch.ones(num_tokens))

        self.channel_mixer = Projector.from_kwargs(
            in_features=num_channels,
            out_features=num_channels,
            expert_type=ExpertType.FFN,
            dim_feedforward=num_channels * channel_expansion,
            **projector_kwargs
        )
        self.channel_scale = nn.Parameter(torch.ones(num_channels))

    def forward(self, x: Tensor):
        res = x
        x = rearrange(x, "... t c -> ... c t")
        x = self.token_mixer(x) * self.token_scale
        x = rearrange(x, "... c t -> ... t c")
        x = res + x
        x = self.channel_mixer(x) * self.channel_scale
        return x
# EOF