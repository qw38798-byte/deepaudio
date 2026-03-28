import torch
from torch import nn, Tensor

from .config import (
    BackboneConfig,
    Config,
    DecoderConfig,
    EncoderConfig,
    SkipConnection,
)
from .module.spectral import Decoder as SpectralDecoder
from .module.spectral import Encoder as SpectralEncoder
from .module.temporal import Decoder as TemporalDecoder
from .module.temporal import Encoder as TemporalEncoder
from deepaudio.model.utils.spectral import (
    Config as SpectralConfig,
    OutputFormat,
    STFTConfig,
    SpectralTransform as SpectralTransform,
)


class DynaSep(nn.Module):
    #
    # UNet-Style
    # Predict Mask
    def __init__(
        self,
        config: Config,
    ):
        super().__init__()
        self.config = config
        self.spectral_transform: SpectralTransform | None = None
        if config.is_temporal:
            self.encoder = TemporalEncoder(config.encoder_config, config.backbone_config)
            self.decoder = TemporalDecoder(config.decoder_config, config.backbone_config)
        else:
            self.encoder = SpectralEncoder(config.encoder_config, config.backbone_config)
            self.decoder = SpectralDecoder(config.decoder_config, config.backbone_config)
            self.spectral_transform = SpectralTransform(config.spectral_config)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input of shape (batch, channels, time), got {tuple(x.shape)}.")

        if self.config.is_temporal:
            return self._forward_temporal(x)
        return self._forward_spectral(x)

    def _forward_temporal(self, x: Tensor) -> Tensor:
        latent, buffer_list, output_shape = self.encoder(x)
        return self.decoder(latent, buffer_list, output_shape=output_shape)

    def _forward_spectral(self, x: Tensor) -> Tensor:
        if self.spectral_transform is None:
            raise RuntimeError("Spectral forward requires `spectral_config`.")

        spectrogram = self.spectral_transform.stft(x)
        spectral_features = self.spectral_transform.spectrogram_to_input(spectrogram)
        if spectral_features.size(1) != self.config.encoder_config.input_channels:
            raise ValueError(
                "Spectral encoder input_channels must match packed STFT channels, "
                f"got {self.config.encoder_config.input_channels} and {spectral_features.size(1)}."
            )

        latent, buffer_list, output_shape = self.encoder(spectral_features)
        prediction = self.decoder(latent, buffer_list, output_shape=output_shape)
        estimated_spectrogram = self.spectral_transform.output_to_spectrogram(
            prediction,
            reference_spectrogram=spectrogram,
        )
        return self.spectral_transform.istft(estimated_spectrogram, length=x.size(-1))

    @classmethod
    def from_kwargs(
        cls,
        *,
        input_channels: int = 2,
        output_channels: int | None = None,
        block_channels: tuple[int, ...] = (128, 256, 512, 768, 1024, 1024),
        strides: tuple[int, ...] = (2, 2, 2, 4, 4, 4),
        experts_per_block: tuple[int, ...] = (8, 8, 8, 8, 8, 8),
        router_pool_size: int | None = 2048,
        use_dynamic_conv: bool = True,
        pre_norm: bool = True,
        skip_connection: SkipConnection = SkipConnection.CONCAT,
        spectral_config: SpectralConfig | None = None,
        output_mask: bool = False,
        stft_config: STFTConfig | None = None,
    ) -> "DynaSep":
        is_spectral = spectral_config is not None or stft_config is not None or output_mask
        if spectral_config is None and (stft_config is not None or output_mask):
            spectral_config = SpectralConfig(
                stft_config=STFTConfig() if stft_config is None else stft_config,
                output_format=(
                    OutputFormat.COMPLEX_MASK
                    if output_mask
                    else OutputFormat.COMPLEX_SPECTRUM
                ),
            )
        elif spectral_config is not None and output_mask:
            spectral_config.output_format = OutputFormat.COMPLEX_MASK

        backbone_config = BackboneConfig(
            block_channels=block_channels,
            strides=strides,
            experts_per_block=experts_per_block,
            router_pool_size=router_pool_size,
            use_dynamic_conv=use_dynamic_conv,
            pre_norm=pre_norm,
        )
        spectral_transform = (
            SpectralTransform(spectral_config)
            if spectral_config is not None
            else None
        )
        spectral_input_channels = (
            spectral_transform.input_channels(input_channels)
            if spectral_transform is not None
            else input_channels
        )
        spectral_output_channels = (
            spectral_transform.output_channels(input_channels)
            if spectral_transform is not None
            else (input_channels if output_channels is None else output_channels)
        )
        encoder_config = EncoderConfig(input_channels=spectral_input_channels)
        decoder_config = DecoderConfig(
            output_channels=spectral_output_channels if output_channels is None else output_channels,
            skip_connection=skip_connection,
        )
        return cls(
            Config(
                backbone_config=backbone_config,
                encoder_config=encoder_config,
                decoder_config=decoder_config,
                spectral_config=spectral_config,
            )
        )
