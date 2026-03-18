from dataclasses import dataclass, asdict
from typing import Tuple, Optional, Literal
from torch import nn

from deepaudio.module.conv.block import (
    ConvBlock, ConvTransposeBlock,
    DynamicConvConfig, DynamicConvTransposeConfig, BlockConfig
)
from deepaudio.module.vector_quantizer.finite_scalar import FSQConfig, FiniteScalarQuantizer


@dataclass
class DynamicConfig:
    num_experts: int = 8
    strategy: Literal["std", "var", "range"] = "std"
    betas: Tuple[float, float, float] = (0.9, 0.9, 0.9)
    prior_strength: int = 0
    iterations: int = 0
    temperature: Literal["log1p", "log", "abslog"] = "log"
    disabled: bool = False #! Only for comparison
    detect_anomaly: bool = False
    dropout: Optional[float] = None


@dataclass
class EncoderConfig:
    in_channels: int = 2
    dim: int = 128
    hiddens_list: Tuple[int, ...] = (160, 320, 480, 640, 960, 1280)
    stride_list: Tuple[int, ...] = (2, 2, 2, 4, 4, 4)
    dynamic_config: DynamicConfig = None
    block_config: BlockConfig = None
    resolution: int = 2048
    enable_ta: bool = True

    def __post_init__(self):
        if self.dynamic_config is None:
            self.dynamic_config = DynamicConfig()

        if self.block_config is None:
            self.block_config = BlockConfig(
                norm_type=None,
                act_type="snake",
            )

    @classmethod
    def from_dynamic_kwargs(cls, *args, **kwargs):
        return cls(dynamic_config=DynamicConfig(*args, **kwargs))


class Encoder(nn.Sequential):
    def __init__(self, config: EncoderConfig = None):
        if config is None:
            config = EncoderConfig()

        conv_in = nn.Conv1d(
            config.in_channels,
            config.dim,
            kernel_size=7,
            padding=3,
            bias=False
        )

        dim_list = (config.dim, *config.hiddens_list)

        layers = [conv_in]
        resolution = config.resolution
        for i, (dim_in, dim_out) in enumerate(zip(dim_list[:-1], dim_list[1:])):
            stride = config.stride_list[i]
            layers.append(ConvBlock(
                conv_config=DynamicConvConfig.from_kwargs(
                    dims=1,
                    in_channels=dim_in,
                    out_channels=dim_out,
                    kernel_size=2 * stride,
                    stride=stride,
                    pool_size=resolution if config.enable_ta else None,
                    **asdict(config.dynamic_config),
                ),
                block_config=config.block_config,
            ))
            resolution //= stride

        super().__init__(*layers)


QuantizerConfig = FSQConfig
Quantizer = FiniteScalarQuantizer


@dataclass
class DecoderConfig:
    in_channels: int = 1280
    hiddens_list: Tuple[int, ...] = (960, 640, 480, 320, 160, 128)
    stride_list: Tuple[int, ...] = (4, 4, 4, 2, 2, 2)
    dynamic_config: DynamicConfig = None
    block_config: BlockConfig = None
    resolution: int = 4
    out_channels: int = 2
    enable_ta: bool = True

    def __post_init__(self):
        if self.dynamic_config is None:
            self.dynamic_config = DynamicConfig()

        if self.block_config is None:
            self.block_config = BlockConfig(
                norm_type=None,
                act_type="snake",
            )

        self.hiddens_list = list(self.hiddens_list)
        self.stride_list = list(self.stride_list)

    @classmethod
    def from_dynamic_kwargs(cls, *args, **kwargs):
        return cls(dynamic_config=DynamicConfig(*args, **kwargs))


class Decoder(nn.Sequential):
    def __init__(
        self,
        config: DecoderConfig = None,
    ):
        if config is None:
            config = DecoderConfig()

        dim_list = (config.in_channels, *config.hiddens_list)

        layers = []

        resolution = config.resolution

        for i, (dim_in, dim_out) in enumerate(zip(dim_list[:-1], dim_list[1:])):
            stride = config.stride_list[i]
            layers.append(ConvTransposeBlock(
                conv_config=DynamicConvTransposeConfig.from_kwargs(
                    dims=1,
                    in_channels=dim_in,
                    out_channels=dim_out,
                    kernel_size=2 * stride,
                    stride=stride,
                    **asdict(config.dynamic_config),
                    pool_size=resolution if config.enable_ta else None,
                    ),
                block_config=config.block_config,
                ),
            )
            resolution *= stride

        layers.append(ConvBlock(
            conv_config=DynamicConvConfig.from_kwargs(
                dims=1,
                in_channels=config.hiddens_list[-1],
                out_channels=config.out_channels,
                kernel_size=7,
                **asdict(config.dynamic_config),
                pool_size=resolution if config.enable_ta else None,
            )
        ))

        super().__init__(*layers, nn.Tanh())


@dataclass
class Config:
    encoder_config: Optional[EncoderConfig] = None
    quantizer_config: Optional[QuantizerConfig] = None
    decoder_config: Optional[DecoderConfig] = None
    def __post_init__(self):
        self.encoder_config = self.encoder_config or EncoderConfig()
        self.quantizer_config = self.quantizer_config or QuantizerConfig(
            hidden_size=self.encoder_config.hiddens_list[-1]
        )
        self.decoder_config = self.decoder_config or DecoderConfig(
            in_channels=self.encoder_config.hiddens_list[-1]
        )

    @classmethod
    def from_dynamic_kwargs(cls, *args, **kwargs):
        return cls(
            encoder_config=EncoderConfig.from_dynamic_kwargs(*args, **kwargs),
            decoder_config=DecoderConfig.from_dynamic_kwargs(*args, **kwargs),
        )

    @classmethod
    def disable_ta(cls):
        return cls(
            encoder_config=EncoderConfig(enable_ta=False),
            decoder_config=DecoderConfig(enable_ta=False),
        )
# EOF