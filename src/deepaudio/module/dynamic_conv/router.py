import math
from typing import Optional

import torch
from torch import nn, Tensor

from deepaudio.module.act import ActType, Act
from deepaudio.module.norm import NormType, Norm
from deepaudio.module.dirichlet_tempering import ADT


def eca_kernel_size(channels: int,  beta: int = 1, gamma: int = 2):
    kernel_size = (int(math.log2(channels)) + beta) // gamma
    if kernel_size % 2 == 0:
        # f"ECA kernel size must be odd, got channels={self.channels}"
        kernel_size += 1
    return kernel_size


class MultiScalePool1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: Optional[int] = None):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.layers = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveMaxPool1d(1), nn.Conv1d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveAvgPool1d(3), nn.Conv1d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveMaxPool1d(3), nn.Conv1d(in_channels, out_channels, 1)),
        ])

    def forward(self, x: Tensor) -> Tensor:
        multi_scale = torch.cat([layer(x) for layer in self.layers], dim=-1) # (b c 8)
        x = multi_scale.mean(dim=-1, keepdim=True) # (b c 1)
        return x


class MultiScalePool2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: Optional[int] = None):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.layers = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Conv2d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Conv2d(in_channels, out_channels, 1)),
            nn.Sequential(nn.AdaptiveMaxPool2d((3, 3)), nn.Conv2d(in_channels, out_channels, 1)),
        ])

    def forward(self, x: Tensor) -> Tensor:
        multi_scale = torch.cat(
            [layer(x).flatten(start_dim=-2) for layer in self.layers],
            dim=-1,
        )
        return multi_scale.mean(dim=-1, keepdim=True).unsqueeze(-1)


class ADTRouter1d(nn.Module):
    def __init__(
        self,
        channels: int,
        num_experts: int,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.SILU,
        weight_norm: bool = False,
        dropout: Optional[float] = None,
        *,
        hidden_size: Optional[int] = None,
        multi_scale: Optional[bool] = None,
        **adt_kwargs
    ):
        super().__init__()
        self.channels = channels
        self.num_experts = num_experts

        self.dropout = nn.Identity() if dropout is None else nn.Dropout1d(dropout)

        if multi_scale is None:
            multi_scale = num_experts >= 10

        if hidden_size is None:
            hidden_size = channels if not multi_scale else channels // 4

        kernel_size = eca_kernel_size(channels)
        conv_1 = nn.Conv1d(channels, hidden_size, kernel_size, padding=kernel_size // 2)
        conv_2 = nn.Conv1d(hidden_size, num_experts, kernel_size=1)

        if weight_norm:
            conv_1 = nn.utils.parametrizations.weight_norm(conv_1)
            conv_2 = nn.utils.parametrizations.weight_norm(conv_2)

        self.layer = nn.Sequential(
            conv_1,
            Norm(norm_type, hidden_size),
            Act(act_type),
            nn.AdaptiveAvgPool1d(1) if not multi_scale else MultiScalePool1d(hidden_size),
            conv_2,
        )

        self.gate = ADT.from_kwargs(
            num_experts=num_experts,
            **adt_kwargs
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.dropout(x)
        # x: (batch_size, channels, time_steps)
        logits: Tensor = self.layer(x) # (batch_size, num_experts, 1)
        return self.gate(logits.squeeze(-1)) # (batch_size, num_experts)


class ADTRouter2d(nn.Module):
    def __init__(
        self,
        channels: int,
        num_experts: int,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.SILU,
        weight_norm: bool = False,
        dropout: Optional[float] = None,
        *,
        hidden_size: Optional[int] = None,
        multi_scale: Optional[bool] = None,
        **adt_kwargs,
    ):
        super().__init__()
        self.channels = channels
        self.num_experts = num_experts

        self.dropout = nn.Identity() if dropout is None else nn.Dropout2d(dropout)

        if multi_scale is None:
            multi_scale = num_experts >= 10

        if hidden_size is None:
            hidden_size = channels if not multi_scale else max(1, channels // 4)

        kernel_size = eca_kernel_size(channels)
        conv_1 = nn.Conv2d(
            channels,
            hidden_size,
            kernel_size,
            padding=kernel_size // 2,
        )
        conv_2 = nn.Conv2d(hidden_size, num_experts, kernel_size=1)

        if weight_norm:
            conv_1 = nn.utils.parametrizations.weight_norm(conv_1)
            conv_2 = nn.utils.parametrizations.weight_norm(conv_2)

        self.layer = nn.Sequential(
            conv_1,
            Norm(norm_type, hidden_size),
            Act(act_type),
            nn.AdaptiveAvgPool2d(1) if not multi_scale else MultiScalePool2d(hidden_size),
            conv_2,
        )
        self.gate = ADT.from_kwargs(
            num_experts=num_experts,
            **adt_kwargs,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.dropout(x)
        logits: Tensor = self.layer(x)
        return self.gate(logits.flatten(start_dim=2).mean(dim=-1))
