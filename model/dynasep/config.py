from dataclasses import dataclass, field
from enum import StrEnum, auto

from deepaudio.model.utils.spectral import Config as SpectralConfig


class SkipConnection(StrEnum):
    NONE = auto()
    ADD = auto()
    CONCAT = auto()


@dataclass
class BackboneConfig:
    block_channels: tuple[int, ...] = (128, 256, 512, 768, 1024, 1024)
    strides: tuple[int, ...] = (2, 2, 2, 4, 4, 4)
    experts_per_block: tuple[int, ...] = (8, 8, 8, 8, 8, 8)
    router_pool_size: int | None = 2048
    use_dynamic_conv: bool = True
    pre_norm: bool = True

    def __post_init__(self) -> None:
        _validate_block_layout(
            block_channels=self.block_channels,
            strides=self.strides,
            experts_per_block=self.experts_per_block,
        )


@dataclass
class EncoderConfig:
    input_channels: int = 2


@dataclass
class DecoderConfig:
    output_channels: int = 2
    skip_connection: SkipConnection = SkipConnection.CONCAT

    @property
    def use_shortcut(self) -> bool:
        return self.skip_connection != SkipConnection.NONE

@dataclass
class Config:
    backbone_config: BackboneConfig = field(default_factory=BackboneConfig)
    encoder_config: EncoderConfig | None = None
    decoder_config: DecoderConfig | None = None
    spectral_config: SpectralConfig | None = None

    def __post_init__(self) -> None:
        if self.encoder_config is None:
            self.encoder_config = EncoderConfig(input_channels=2)
        if self.decoder_config is None:
            self.decoder_config = DecoderConfig(
                output_channels=self.encoder_config.input_channels,
            )

    @property
    def is_temporal(self) -> bool:
        return self.spectral_config is None

    @property
    def output_mask(self) -> bool:
        return False if self.spectral_config is None else "MASK" in self.spectral_config.output_format.name

    @property
    def stft_config(self):
        return None if self.spectral_config is None else self.spectral_config.stft_config

    @property
    def block_channels(self) -> tuple[int, ...]:
        return self.backbone_config.block_channels

    @property
    def strides(self) -> tuple[int, ...]:
        return self.backbone_config.strides

    @property
    def experts_per_block(self) -> tuple[int, ...]:
        return self.backbone_config.experts_per_block

    @property
    def router_pool_size(self) -> int | None:
        return self.backbone_config.router_pool_size


def _validate_block_layout(
    *,
    block_channels: tuple[int, ...],
    strides: tuple[int, ...],
    experts_per_block: tuple[int, ...],
) -> None:
    num_blocks = len(block_channels)
    if len(strides) != num_blocks or len(experts_per_block) != num_blocks:
        raise ValueError(
            "block_channels, strides, and experts_per_block must have the same length."
        )
