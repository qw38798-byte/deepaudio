from typing import Literal

from torch import nn, Tensor

from deepaudio.module import ActType, NormType, Norm
from deepaudio.module.block import (
    DepthwiseSeparableConv1d,
    SqueezeExcitation1d,
    EfficientChannelAttention1d,
)


def _zero_init_module(module: nn.Module) -> None:
    for param in module.parameters():
        nn.init.zeros_(param)


class TemporalPath(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        num_layers: int = 1,
        compression: int = 4,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        causal: bool = True,
        residual_attention: Literal["eca", "se"] | None = None,
        segment_size: int | None = None,
    ):
        super().__init__()

        assert channels % compression == 0
        assert kernel_size % 2 == 1

        hidden_size = channels // compression
        self.channels = channels
        self.residual_attention = residual_attention
        self.segment_size = segment_size

        layers = []

        for _ in range(num_layers):
            residual_out = DepthwiseSeparableConv1d(
                in_channels=hidden_size,
                out_channels=channels,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) // 2,
                norm_type=norm_type,
                act_type=act_type,
                causal=causal,
            )
            _zero_init_module(residual_out.pointwise)

            layers.append(nn.Sequential(
                Norm(norm_type, channels),
                DepthwiseSeparableConv1d(
                    in_channels=channels,
                    out_channels=hidden_size * 2,
                    kernel_size=kernel_size,
                    padding=(kernel_size - 1) // 2,
                    norm_type=norm_type,
                    act_type=act_type,
                    causal=causal,
                ),
                nn.GLU(dim=1),
                residual_out,
                self._create_residual_attention()
            ))

        self.layers = nn.ModuleList(layers)

    def _create_residual_attention(self):
        match self.residual_attention:
            case "eca":
                return EfficientChannelAttention1d(
                    channels=self.channels,
                    pool_size=self.segment_size
                )
            case "se":
                return SqueezeExcitation1d(
                    channels=self.channels,
                    pool_size=self.segment_size
                )
            case _:
                return nn.Identity()

    def forward(self, x: Tensor):
        for layer in self.layers:
            x = x + layer(x)
        return x


class TemporalPathes(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        num_layers_per_section: tuple[int, ...],
        *,
        compression: int = 4,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        causal: bool = True,
        residual_attention: Literal["eca", "se"] | None = None,
        segment_size: int | None = None,
    ):
        super().__init__()

        self.temporal_blocks = nn.ModuleList([
            TemporalPath(
                channels=channels,
                kernel_size=kernel_size,
                num_layers=num_layers,
                compression=compression,
                norm_type=norm_type,
                act_type=act_type,
                causal=causal,
                residual_attention=residual_attention,
                segment_size=segment_size,
            )
            for num_layers in num_layers_per_section
        ])

    def forward(self, section_tensors: list[Tensor]):
        outputs = []
        for section, block in zip(section_tensors, self.temporal_blocks):
            outputs.append(block(section))
        return outputs
# EOF
