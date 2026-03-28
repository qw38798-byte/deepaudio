import torch
import math

from torch import nn, Size, Tensor
from typing import Tuple
from dataclasses import dataclass

from ..utils import ConvBlock, ConvTransposeBlock, CABlock
from ..wrapper import act, conv_nd
from ..transformer.local import EncoderBlock as AttnBlock
from deepaudio.utils.types import NormType, ActType


@dataclass(eq=False)
class ResBlock(nn.Module):
    channels: int
    kernel_size: int | Size = 3
    dilation: int | Size = 1
    norm_type: NormType = NormType.GROUP
    act_type: ActType = ActType.RELU

    def __post_init__(self):
        super().__init__()

        self.conv = ConvBlock(
            dims=1,
            in_channels=self.channels,
            out_channels=self.channels,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            norm_type=self.norm_type,
            act_type=self.act_type,
        )

    def forward(self, x: Tensor):
        res = x
        return res + self.conv(x)


@dataclass(eq=False)
class EncoderBlock(nn.Module):
    in_channels: int
    out_channels: int
    window_sizes: Tuple[int]
    stride: int = 2
    kernel_size: int | Size = 7
    dilation_list: Tuple[int] = (1, 3, 5)
    reduction: int = None
    norm_type: NormType = NormType.GROUP
    act_type: ActType = ActType.RELU

    def __post_init__(self):
        super().__init__()

        _create_resblock= lambda dilation: ResBlock(
            channels=self.in_channels,
            kernel_size=self.kernel_size,
            dilation=dilation,
            norm_type=self.norm_type,
            act_type=self.act_type,
        )

        self.resblock = nn.Sequential(*[
            _create_resblock(dilation) for dilation in self.dilation_list
        ])

        self.time_attn = AttnBlock(
            dim=self.in_channels,
            window_sizes=self.window_sizes,
            # weight_norm=True,
        )

        self.channel_attn = CABlock(
            dims=1,
            channels=self.in_channels,
            hidden_size=self.reduction,
            pool_size=self.window_sizes[0] + 1,
            padding=(self.window_sizes[0] + 1) // 2
        )

        self.dsbclok = ConvBlock(
            1,
            self.in_channels,
            self.out_channels,
            kernel_size=2 * self.stride,
            stride=self.stride,
            norm_type=self.norm_type,
            act_type=self.act_type,
        )

    def forward(self, x: Tensor):
        x = self.resblock(x)
        res = self.time_attn(x)
        x = x + self.channel_attn(res)
        return self.dsbclok(x)


@dataclass(eq=False)
class DecoderBlock(nn.Module):
    in_channels: int
    out_channels: int
    stride: int = 2
    kernel_size: int | Size = 7
    dilation_list: Tuple[int] = (1, 3, 5)
    reduction: int = None
    window_sizes: Tuple[int] = None
    norm_type: NormType = NormType.RMS
    act_type: ActType = ActType.SNAKE

    def __post_init__(self):
        super().__init__()

        self.usblock = nn.Sequential(
            ConvTransposeBlock(
                1,
                self.in_channels,
                self.in_channels,
                kernel_size=2 * self.stride,
                stride=self.stride,
                groups=self.in_channels,
                norm_type=self.norm_type,
                act_type=self.act_type,
            ),
            ConvBlock(
                1,
                self.in_channels,
                self.out_channels,
                kernel_size=1,
                norm_type=self.norm_type,
                act_type=self.act_type,
            )
        )

        self.time_attn = AttnBlock(
            dim=self.out_channels,
            window_sizes=self.window_sizes,
            # weight_norm=True,
        )

        self.channel_attn = CABlock(
            dims=1,
            channels=self.out_channels,
            hidden_size=self.reduction,
            pool_size=self.window_sizes[0] + 1,
            padding=(self.window_sizes[0] + 1) // 2
        )

        _create_resblock= lambda dilation: ResBlock(
            channels=self.out_channels,
            kernel_size=self.kernel_size,
            dilation=dilation,
            norm_type=self.norm_type,
            act_type=self.act_type,
        )

        self.resblock = nn.Sequential(*[
            _create_resblock(dilation) for dilation in self.dilation_list
        ])

    def forward(self, x: Tensor):
        x = self.usblock(x)
        res = self.time_attn(x)
        x = x + self.channel_attn(res)
        x = self.resblock(x)
        return x

# Align with DAC
DEFAULT_HIDDENS_LIST = (128, 256, 512, 1024)
DEFAULT_STRIDE_LIST = (2, 4, 8, 8)


def _window_sizes(scale, stride):
    # scale + 1, scale // 2 + 1, ...
    windows_sizes = []
    for k in range(int(math.log2(stride)) + 1):
        s = (int(scale // 2 ** k) - 1)
        if s > 0:
            windows_sizes.append(s)
    return windows_sizes


@dataclass(eq=False)
class Encoder(nn.Sequential):
    in_channels: int = 2
    dim: int = 64
    hiddens_list: int = DEFAULT_HIDDENS_LIST
    stride_list: Tuple[int] = DEFAULT_STRIDE_LIST
    reduction_list: Tuple[int] = None
    kernel_size: int | Size = 7
    norm_type: NormType = NormType.GROUP
    act_type: ActType = ActType.RELU
    out_channels: int = 2048

    def __post_init__(self):
        super().__init__()

        self.num_layers = len(self.stride_list)
        self.field_size = torch.tensor(self.stride_list).cumprod(dim=0)

        self.reduction_list = self.reduction_list or (None, ) * self.num_layers

        layers = [conv_nd(1,
            self.in_channels, self.dim, 7,
            padding=3,
            bias=self.norm_type is None
        )]

        dim_list = (self.dim, *self.hiddens_list)

        scale = 512

        for dim_in, dim_out, stride, reduction, in zip(
            dim_list[:-1], dim_list[1:],
            self.stride_list, self.reduction_list
        ):
            layers.append(EncoderBlock(
                in_channels=dim_in,
                out_channels=dim_out,
                stride=stride,
                kernel_size=self.kernel_size,
                reduction=reduction,
                window_sizes=_window_sizes(scale, stride),
                norm_type=self.norm_type,
                act_type=self.act_type,
            ))
            scale /= stride

        layers.append(ConvBlock(
            1,
            in_channels=self.hiddens_list[-1],
            out_channels=self.out_channels,
            kernel_size=3,
            norm_type=self.norm_type,
            act_type=self.act_type,
        ))

        super().__init__(*layers)


@dataclass(eq=False)
class Decoder(nn.Sequential):
    in_channels: int = 2048
    dim: int = 1536
    hiddens_list: int = tuple(reversed(DEFAULT_HIDDENS_LIST))
    stride_list: Tuple[int] = tuple(reversed(DEFAULT_STRIDE_LIST))
    reduction_list: Tuple[int] = None
    kernel_size: int | Size = 7
    norm_type: NormType = NormType.RMS
    act_type: ActType = ActType.SNAKE
    out_channels: int = 2

    def __post_init__(self):
        super().__init__()
        self.num_layers = len(self.stride_list)

        self.reduction_list = self.reduction_list or (None, ) * self.num_layers

        layers = [ConvBlock(1,
            self.in_channels, self.dim, 3,
            norm_type=self.norm_type, act_type=self.act_type
        )]

        scale = 1
        dim_list = (self.dim, *self.hiddens_list)

        for dim_in, dim_out, stride, reduction in zip(
            dim_list[:-1], dim_list[1:],
            self.stride_list, self.reduction_list
        ):
            scale *= stride
            window_sizes = _window_sizes(scale, stride)
            layers.append(DecoderBlock(
                in_channels=dim_in,
                out_channels=dim_out,
                stride=stride,
                kernel_size=self.kernel_size,
                reduction=reduction,
                window_sizes=window_sizes,
                norm_type=self.norm_type,
                act_type=self.act_type,
            ))

        layers.append(ConvBlock(
            1,
            in_channels=self.hiddens_list[-1],
            out_channels=self.out_channels,
            kernel_size=7,
            padding=3,
            norm_type=self.norm_type,
            act_type=self.act_type,
        ))

        super().__init__(*layers, act(ActType.TANH))
# EOF