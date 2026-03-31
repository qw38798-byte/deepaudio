import torch
from torch import nn, Tensor

from deepaudio.model.utils.spectral import SpectralTransform

from .config import (
    BackboneConfig,
    Config,
    SkipConnection,
)
from .module.spectral import Decoder as SpectralDecoder
from .module.spectral import Encoder as SpectralEncoder
from .module.temporal import Decoder as TemporalDecoder
from .module.temporal import Encoder as TemporalEncoder
from deepaudio.protocol.model.spectral import (
    Config as SpectralConfig, STFTConfig,
    InputFormat,
    OutputFormat,
)


class DynaSep(nn.Module):
    def __init__(
        self,
        config: Config,
    ):
        super().__init__()
        self.config = config
        self.num_channels = config.num_channels
        self.sample_rate = config.sample_rate
        self.sources = list(config.sources)
        self.spectral_transform: SpectralTransform | None = None
        if config.is_temporal:
            self.spectral_transform = None
            self.in_proj = nn.Conv1d(
                in_channels=config.num_channels,
                out_channels=self.base_channels,
                kernel_size=1,
            )
            self.encoder = TemporalEncoder(config.backbone_config)
            self.decoder = TemporalDecoder(config.backbone_config)
            self.out_proj = nn.Conv1d(
                in_channels=self.base_channels,
                out_channels=self.num_channels * self.num_sources,
                kernel_size=1
            )

        else:
            self.spectral_transform = SpectralTransform(config.spectral_config)
            self.in_proj = nn.Conv2d(
                in_channels=self.spectral_transform.input_channels(self.num_channels),
                out_channels=self.base_channels,
                kernel_size=1,
            )
            self.encoder = SpectralEncoder(config.backbone_config)
            self.decoder = SpectralDecoder(config.backbone_config)
            self.out_proj = nn.Conv2d(
                in_channels=self.base_channels,
                out_channels=self.spectral_transform.output_channels(self.num_channels * self.num_sources),
                kernel_size=1,
            )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input of shape (batch, channels, time), got {tuple(x.shape)}.")

        if self.config.is_temporal:
            stacked_waveforms = self._forward_temporal(x)
        else:
            stacked_waveforms = self._forward_spectral(x)
        return self.to_named_waveforms(stacked_waveforms)

    def _forward_temporal(self, x: Tensor) -> Tensor:
        latent = self.in_proj(x)
        latent, buffer_list, output_shape = self.encoder(latent)
        latent = self.decoder(latent, buffer_list, output_shape=output_shape)
        stacked_waveforms = self.out_proj(latent)
        return self._reshape_stacked_waveforms(stacked_waveforms)

    def _forward_spectral(self, x: Tensor) -> Tensor:
        if self.spectral_transform is None:
            raise RuntimeError("Spectral forward requires `spectral_config`.")

        spectrogram = self.spectral_transform.stft(x)
        spectral_features = self.spectral_transform.spectrogram_to_input(spectrogram)
        spectral_features = self.in_proj(spectral_features)
        latent, buffer_list, output_shape = self.encoder(spectral_features)
        prediction = self.decoder(latent, buffer_list, output_shape=output_shape)
        prediction = self.out_proj(prediction)

        estimated_spectrograms = []
        for i in range(self.num_sources):
            estimated_spectrograms.append(self.spectral_transform.output_to_spectrogram(
                prediction[:, i::self.num_sources,],
                reference_spectrogram=spectrogram,
            ))
        stacked_spectrograms = torch.cat(estimated_spectrograms, dim=1)
        stacked_waveforms = self.spectral_transform.istft(stacked_spectrograms, length=x.size(-1))

        return self._reshape_stacked_waveforms(stacked_waveforms)

    @classmethod
    def from_kwargs(
        cls,
        *,
        # global config
        num_channels: int = 2,
        sample_rate: int = 44100,
        sources: tuple[str, ...] = ("vocals", "drums", "bass", "other"),
        # backbone config
        base_channels: int = 64,
        block_channels: tuple[int, ...] = (128, 256, 512, 768, 1024, 1024),
        strides: tuple[int, ...] = (2, 2, 2, 4, 4, 4),
        experts_per_block: tuple[int, ...] = (8, 8, 8, 8, 8, 8),
        router_pool_size: int | None = 2048,
        use_dynamic_conv: bool = True,
        pre_norm: bool = True,
        skip_connection: SkipConnection = SkipConnection.CONCAT,
        # spectral config
        input_format: InputFormat | str | None = None,
        output_format: OutputFormat | str | None = None,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
    ) -> "DynaSep":
        if input_format is None and output_format is None:
            spectral_config = None
        else:
            spectral_config = SpectralConfig.from_kwargs(
                input_format=input_format,
                output_format=output_format,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                normalized=normalized,
                pad_mode=pad_mode,
            )

        backbone_config = BackboneConfig(
            base_channels=base_channels,
            block_channels=block_channels,
            strides=strides,
            experts_per_block=experts_per_block,
            router_pool_size=router_pool_size,
            use_dynamic_conv=use_dynamic_conv,
            pre_norm=pre_norm,
            skip_connection=skip_connection,
        )

        return cls(
            Config(
                num_channels=num_channels,
                sample_rate=sample_rate,
                sources=sources,
                backbone_config=backbone_config,
                spectral_config=spectral_config,
            )
        )

    @property
    def num_sources(self) -> int:
        return len(self.sources)

    @property
    def base_channels(self) -> int:
        return self.config.backbone_config.base_channels

    def _reshape_stacked_waveforms(self, waveform: Tensor) -> Tensor:
        if waveform.ndim != 3:
            raise ValueError(
                "Expected decoder waveform output of shape (batch, channels, time), "
                f"got {tuple(waveform.shape)}."
            )
        batch_size, num_output_channels, num_frames = waveform.shape
        expected_channels = self.num_channels * self.num_sources
        if num_output_channels != expected_channels:
            raise ValueError(
                "Decoder output channels must equal num_channels * num_sources, "
                f"got {num_output_channels} and expected {expected_channels}."
            )
        return waveform.view(batch_size, self.num_sources, self.num_channels, num_frames)

    def to_named_waveforms(self, stacked_waveforms: Tensor) -> dict[str, Tensor]:
        if stacked_waveforms.ndim != 4:
            raise ValueError(
                "Expected stacked source waveforms of shape (batch, sources, channels, time), "
                f"got {tuple(stacked_waveforms.shape)}."
            )
        return {
            source: stacked_waveforms[:, i]
            for i, source in enumerate(self.sources)
        }
# EOF