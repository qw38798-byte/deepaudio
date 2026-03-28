# SCNet: https://arxiv.org/pdf/2401.13276
import torch

from torch.nn.functional import pad
from deepaudio.module.utils import norm, act, FiLM
from deepaudio.utils.types import NormType, ActType
from torch import Tensor, nn as nn
from dataclasses import dataclass
from typing import List, Tuple
from einops import rearrange


@dataclass(eq=False)
class ConvBlock(nn.Module):
    """ A Conv1d Block From

    GN -> Conv1d -> GLU -> DWConv1d -> GN -> SiLU -> Conv1d
    """
    channels: int
    compress: int = 4
    kernel_size: int = 3
    num_layers: int = 1
    norm_type: NormType = NormType.GROUP
    def __post_init__(self):
        super().__init__()

        assert self.kernel_size % 2 == 1
        self.padding = self.kernel_size // 2
        self.hiddens = self.channels // self.compress

        self.layers = nn.ModuleList([nn.Sequential(
            norm(self.norm_type, self.channels),
            nn.Conv1d(
                self.channels,
                2*self.hiddens,
                self.kernel_size,
                padding=self.padding
            ),
            act(ActType.GLU, dim=1),
            # depth-wise conv
            nn.Conv1d(
                self.hiddens,
                self.hiddens,
                self.kernel_size,
                padding=self.padding,
                groups=self.hiddens
            ),
            norm(self.norm_type, self.hiddens),
            act(ActType.SILU),
            nn.Conv1d(self.hiddens, self.channels, 1),
        ) for _ in range(self.num_layers)])

    def forward(self, x: Tensor):
        for layer in self.layers:
            x = x + layer(x)
        return x


@dataclass(eq=False)
class DSBlock(nn.Module):
    """
    Implements a Sparse Down-sample Layer for processing different frequency bands separately.

    Workflow:

    - Split x (b c f t) into bands: band_1 (b c f1 t), ..., band_N (b c fN t)

    - Downsample each band: band_i (b c fi t) -> band_1 (b c fi/si t)

    Args:
        in_channels (int):

        out_channels (int):

        ratio_list (List(float)): (r1, ..., rN), then fi = F * ri

        kernel_list (List(int)): (k1, ..., kN)

        stride_list (List(int)): (s1, ..., sN)
    """
    in_channels: int
    out_channels: int

    kernel_size_list: Tuple[int] = (3, 4, 16)
    stride_list: Tuple[int] = (1, 4, 16)

    def __post_init__(self):
        super().__init__()

        assert len(self.kernel_size_list) == len(self.stride_list)

        self.layers = nn.ModuleList([
            nn.Conv2d(
                self.in_channels,
                self.out_channels,
                (kernel_size, 1),
                stride=(stride, 1),
            )
        for kernel_size, stride in zip(self.kernel_size_list, self.stride_list)])

    def forward(self, band_list: List[Tensor]) -> Tuple[List[Tensor], List[Tuple[int, int]]]:
        """
        _summary_

        Args:
            band_list (Tensor): (b c f t)

        Returns:
            bands (List[Tensor]): (b c (f1/s1 + ... + fN/sN) t)
        """
        output_list = []

        for band, layer, kernel_size, stride in zip(
            band_list, self.layers, self.kernel_size_list, self.stride_list
        ):
            F_i = band.size(2)

            if stride == 1:
                num_paddings = kernel_size - stride
            else:
                num_paddings = (stride - F_i % stride) % stride

            pad_left = num_paddings // 2
            pad_right = num_paddings - pad_left

            band = pad(band, (0, 0, pad_left, pad_right))
            output = layer(band)

            output_list.append(output)

        return output_list


@dataclass(eq=False)
class USBlock(nn.Module):
    """
    Reverse the output from Downsampler

    """
    in_channels: int
    out_channels: int
    kernel_size_list: Tuple[int] = (3, 4, 16)
    stride_list: Tuple[int] = (1, 4, 16)

    def __post_init__(self):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.ConvTranspose2d(
                self.in_channels,
                self.out_channels,
                (kernel_size, 1),
                stride=(stride, 1),
            )
        for kernel_size, stride in zip(self.kernel_size_list, self.stride_list)])

    def forward(self, band_list: List[Tensor]) -> Tensor:
        output_list = []
        for band, layer in zip(band_list, self.layers):
            output: Tensor = layer(band)
            output_list.append(output)

        return output_list


@dataclass(eq=False)
class EncoderBlock(nn.Module):
    """

    Workflow:

    - Downsample different frequency bands separately.

    - Concatenate bands into output y (b c f' t): (b c f1/s1 t) + ... + (b c fN/sN t)

    - Aggregate output (b c f' t)

    """
    in_channels: int
    out_channels: int
    features: int = None
    # Downsampler
    kernel_size_list: Tuple[int] = (3, 4, 16)
    stride_list: Tuple[int] = (1, 4, 16)
    # ConvBlock
    depth_list: Tuple[int] = (3, 2, 1)
    compress: int = 4

    def __post_init__(self):
        super().__init__()

        assert len(self.depth_list) == len(self.kernel_size_list) == len(self.depth_list)

        if self.features is not None:
            self.film_list_0 = nn.ModuleList([
                FiLM(self.in_channels, self.features, return_gamma=False, dim=False)
            for _ in range(len(self.kernel_size_list))])

            self.film_list_1 = nn.ModuleList([
               FiLM(self.out_channels, self.features, return_gamma=True, dim=False)
            for _ in range(len(self.kernel_size_list))])

        self.dowmsampler = DSBlock(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size_list=self.kernel_size_list,
            stride_list=self.stride_list
        )

        self.conv_list = nn.ModuleList([
            nn.Sequential(
                act(ActType.GELU),
                ConvBlock(
                    channels=self.out_channels,
                    compress=self.compress,
                    kernel_size=3,
                    num_layers=depth,
                ))
        for depth in self.depth_list])

        self.global_conv = nn.Conv2d(
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, band_list: List[Tensor], condition: Tensor = None):
        """

        band_list -> (band_list_ds, skip)

        - band_list (List[Tensor]): [(b c f_i t)]

        - band_list_ds (List[Tensor]): [(b c f_i/s_i t)]

        - skip (Tensor): (b c f t), where f = f_1/s_1 + ... + f_N/s_N

        Args:
            condition (Tensor): b c
        """
        assert len(band_list) == len(self.kernel_size_list)

        if self.features is not None:
            band_list = [
                film(band, condition)
                for film, band in zip(self.film_list_0, band_list)
            ]

        band_list = self.dowmsampler.forward(band_list)

        if self.features is not None:
            band_list, gamma_list = zip(*[
                film(band, condition) for film, band in zip(self.film_list_1, band_list)
            ])

        y_list: List[Tensor] = []
        for i, band, conv in enumerate(zip(band_list, self.conv_list)):
            x = rearrange(band, "b c f t -> (b f) c t")
            y = conv(x)
            y = rearrange(y, "(b f) c t -> b c f t", f=band.size(2))
            if self.features is not None:
                y = y * gamma_list[i]
            y_list.append(y)

        split_size = [y.size(2) for y in y_list]
        skip = torch.cat(y_list, dim=2) # (b c f t)

        y: Tensor = self.global_conv(skip)
        return y.split(split_size, dim=2), skip


@dataclass(eq=False)
class DecoderBlock(nn.Module):
    in_channels: int
    out_channels: int
    # Downsampler
    target_split_size: Tuple[int]
    features: int = None
    kernel_size_list: Tuple[int] = (3, 4, 16)
    stride_list: Tuple[int] = (1, 4, 16)
    # ConvBlock
    kernel_size: int = 3

    def __post_init__(self):
        super().__init__()

        self.fusion_layer = nn.Sequential(
            nn.Conv2d(
                self.in_channels * 2,
                self.in_channels * 2,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2
            ),
            act(ActType.GLU, dim=1),
        )

        self.film_list = nn.ModuleList([
            FiLM(self.in_channels, self.features, return_gamma=True, dim=False)
        for _ in range(len(self.kernel_size_list))])

        self.upsampler = USBlock(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size_list=self.kernel_size_list,
            stride_list=self.stride_list
        )

    def forward(
        self,
        band_list: List[Tensor],
        skip: Tensor = None,
        condition: Tensor = None,
    ):
        split_size = [band.size(2) for band in band_list]

        if self.features is not None:
            band_list, gamma_list = zip(*[
                film(band, condition) for film, band in zip(self.film_list, band_list)
            ])
        x = torch.cat(band_list, dim=2)

        if skip is not None:
            x = x + skip
        else:
            x = x.repeat(1, 2, 1, 1)

        x: Tensor = self.fusion_layer(x)
        band_list = x.split(split_size, dim=2)

        if self.features is not None:
            band_list = [
                band * gamma for band, gamma in zip(band_list, gamma_list)
            ]

        band_list = self.upsampler(band_list)

        output_list = []
        for band, target_size in zip(band_list, self.target_split_size):
            # Trim each band
            cur_size = band.size(2)
            dist = (cur_size - target_size) // 2
            band = band[:, :, dist:dist + target_size, :]
            output_list.append(band)

        return output_list


@dataclass(eq=False)
class RNNCell(nn.Module):
    dim: int
    expand: int = 1
    biridirectional: bool = True

    def __post_init__(self):
        super().__init__()

        self.hiddens = self.dim * self.expand

        self.layers = nn.ModuleList([nn.ModuleDict({
            "norm": nn.LayerNorm(self.dim),
            "lstm": nn.LSTM(
                self.dim,
                self.hiddens,
                batch_first=True,
                bidirectional=self.biridirectional,
            ),
            "linear": nn.Linear(self.hiddens * (2 if self.biridirectional else 1), self.dim),
        }) for _ in range(2)])

    def forward(self, x: Tensor):
        B = x.size(0)
        skip = x # (b f t c)
        # frequency path
        x = self.layers[0]["norm"](x)
        x = rearrange(x, "b f t c -> (b t) f c")
        x, _ = self.layers[0]["lstm"](x)
        x = self.layers[0]["linear"](x)
        x = rearrange(x, "(b t) f c -> b f t c", b=B)
        x = x + skip

        skip = x
        # time path
        x = self.layers[1]["norm"](x)
        x = rearrange(x, "b f t c -> (b f) t c")
        x, _ = self.layers[1]["lstm"](x)
        x = self.layers[1]["linear"](x)
        x = rearrange(x, "(b f) t c -> b f t c", b=B)
        x = x + skip
        return x


@dataclass(eq=False)
class DualPathRNN(nn.Module):
    dim: int
    features: int = None
    num_layers: int = 2
    expand: int = 1
    biridirectional: bool = True

    def __post_init__(self):
        super().__init__()
        assert self.num_layers % 2 == 0

        if self.features is not None:
            self.film_list = nn.ModuleList([FiLM(
                self.dim, self.features, return_gamma=False
            )])

        self.layer_list = nn.ModuleList([
            DualPathRNN(self.dim * (2 if i % 2 == 1 else 1), self.expand)
            for i in range(self.num_layers)
        ])

    def forward(self, x: Tensor, condition: Tensor = None):
        for i, layer in enumerate(self.layer_list):
            if condition is not None:
                x = self.film_list[i](x, condition)

            x = layer(x)
            if i % 2 == 1:
                x = rearrange(x, "b f t (c p) -> b f t c p", p=2)
                x = torch.view_as_complex(x)
                x = torch.fft.irfft(x, dim=2, norm="ortho")
            else:
                x = torch.fft.rfft(x, dim=2, norm="ortho")
                x = torch.view_as_real(x)
                x = rearrange(x, "b f t c p -> b f t (c p)", p=2)
        return x
# EOF