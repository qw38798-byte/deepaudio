import math
from typing import Optional

from torch import nn, Tensor
from einops import rearrange
from einops.layers.torch import Rearrange

from ..act import ActType, Act
from ..norm import NormType, Norm
from ..conv.eca import ECA


class Embedding(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        hiddens: int = 64,
        use_eca: bool = False,
        act_type: ActType = ActType.SNAKE,
        shared: bool = False
    ):
        create_layer = lambda : nn.Sequential(
            nn.Conv1d(
                1,
                hiddens,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            ECA(dims=1, channels=hiddens) if use_eca else nn.Identity(),
            Act(act_type, channels=hiddens),
            nn.Conv1d(
                hiddens,
                out_channels,
                kernel_size=1,
            ),
        )

        if shared:
            self.layer = create_layer()
        else:
            self.layers = nn.ModuleList([
                create_layer()
                for _ in range(in_channels)
            ])

        self.shared = shared

    def forward(self, x: Tensor):
        if self.shared:
            x = rearrange(x, "b c t -> (b c) 1 t")
            x = self.layer(x)
        else:
            x = rearrange(x, "b c t -> b c 1 t")




class Decompose(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        hiddens: int = 64,
        divider: int = 1,
        groups: int = 2,
        dropout: Optional[float] = None,
        share_embed: bool = False,
        use_eca: bool = False,
        norm_type: NormType = None,
        act_type: ActType = ActType.SNAKE,
    ):
        super().__init__()

        assert in_channels % divider == 0
        n = in_channels // divider

        n_levels = round(math.log(n) / math.log(groups))
        assert groups ** n_levels == n

        self.project = nn.Sequential(
            Rearrange("b (n d) t -> (b n) d t", d=divider),
            nn.Conv1d(
                divider,
                hiddens,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            ECA(dims=1, channels=hiddens) if use_eca else nn.Identity(),
            Norm(norm_type, ),
            Act(act_type, channels=hiddens),
            nn.Conv1d(
                hiddens,
                out_channels,
                kernel_size=1,
                bias=norm_type is None,
            ),
            ECA(dims=1, channels=out_channels) if use_eca else nn.Identity(),
        )

        self.conv_list = nn.ModuleList([nn.Sequential(
            Rearrange("(b n) c t -> b (n c) t", n=groups),
            Norm(norm_type),
            Act(act_type, channels=out_channels * groups),
            nn.Identity() if dropout is None else nn.Dropout1d(dropout),
            nn.Conv1d(
                out_channels * groups,
                out_channels,
                kernel_size=1,
                bias=norm_type is None,
            ),
            ECA(dims=1, channels=out_channels) if use_eca else nn.Identity(),
        )
        for _ in range(n_levels)])

    def forward(self, x: Tensor):
        # b (n c) t
        x = self.project(x) # (b n) d t
        for conv in self.conv_list:
            x = conv(x) # b d t
        return x
# EOF