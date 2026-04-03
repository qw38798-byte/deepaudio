import torch
from torch import Tensor, nn
from deepaudio.protocol.model.spectral import Config, InputFormat, OutputFormat, STFTConfig


class SpectralTransform(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self._window = nn.Buffer(
            torch.hann_window(self.config.stft_config.win_length),
        )

    @classmethod
    def from_kwargs(
        cls,
        *,
        input_format: InputFormat | str = InputFormat.COMPLEX_SPECTRUM,
        output_format: OutputFormat | str = OutputFormat.COMPLEX_SPECTRUM,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
    ) -> "SpectralTransform":
        if isinstance(input_format, str):
            input_format = InputFormat(input_format)
        if isinstance(output_format, str):
            output_format = OutputFormat(output_format)

        return cls(
            Config(
                stft_config=STFTConfig(
                    n_fft=n_fft,
                    hop_length=hop_length,
                    win_length=win_length,
                    center=center,
                    normalized=normalized,
                    pad_mode=pad_mode,
                ),
                input_format=input_format,
                output_format=output_format,
            )
        )

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "SpectralTransform does not implement a default forward(). "
            "Use explicit methods like `stft()`, `spectrogram_to_input()`, `output_to_spectrogram()`, and `istft()`."
        )

    def input_channels(self, waveform_channels: int) -> int:
        return waveform_channels * self.config.input_format.channel_scale

    def output_channels(self, waveform_channels: int) -> int:
        return waveform_channels * self.config.output_format.channel_scale

    @staticmethod
    def waveform_channels(spectrogram: Tensor) -> int:
        if spectrogram.ndim != 4:
            raise ValueError(
                "Spectrogram must have shape (batch, channels, freqs, frames), "
                f"got {tuple(spectrogram.shape)}."
            )
        return spectrogram.size(1)

    @staticmethod
    def _require_complex_spectrogram(spectrogram: Tensor, *, name: str) -> None:
        if spectrogram.ndim != 4:
            raise ValueError(
                f"{name} must have shape (batch, channels, freqs, frames), "
                f"got {tuple(spectrogram.shape)}."
            )
        if not torch.is_complex(spectrogram):
            raise ValueError(
                f"{name} must be a complex spectrogram, got dtype={spectrogram.dtype}."
            )

    @staticmethod
    def _to_float32(x: Tensor) -> Tensor:
        if torch.is_complex(x):
            return x.to(torch.complex64)
        return x.to(torch.float32)

    def stft(self, x: Tensor) -> Tensor:
        x = self._to_float32(x)
        batch_size, num_channels, num_samples = x.shape
        stft = torch.stft(
            x.reshape(batch_size * num_channels, num_samples),
            n_fft=self.config.stft_config.n_fft,
            hop_length=self.config.stft_config.hop_length,
            win_length=self.config.stft_config.win_length,
            window=self._window.to(device=x.device, dtype=x.dtype),
            center=self.config.stft_config.center,
            normalized=self.config.stft_config.normalized,
            return_complex=True,
            pad_mode=self.config.stft_config.pad_mode,
        )
        return stft.view(batch_size, num_channels, stft.size(-2), stft.size(-1))

    def istft(self, spectrogram: Tensor, *, length: int | None = None) -> Tensor:
        self._require_complex_spectrogram(spectrogram, name="spectrogram")
        spectrogram = self._to_float32(spectrogram)
        batch_size, num_channels, num_freqs, num_frames = spectrogram.shape
        waveform: Tensor = torch.istft(
            spectrogram.reshape(batch_size * num_channels, num_freqs, num_frames),
            n_fft=self.config.stft_config.n_fft,
            hop_length=self.config.stft_config.hop_length,
            win_length=self.config.stft_config.win_length,
            window=self._window.to(
                device=spectrogram.device,
                dtype=spectrogram.real.dtype,
            ),
            center=self.config.stft_config.center,
            normalized=self.config.stft_config.normalized,
            length=length,
        )

        if length is not None:
            if waveform.size(-1) != length:
                raise ValueError(
                    "ISTFT returned an unexpected number of samples, "
                    f"got {waveform.size(-1)} and expected {length}."
                )
        return waveform.view(batch_size, num_channels, waveform.size(-1))

    def spectrogram_to_input(self, spectrogram: Tensor) -> Tensor:
        spectrogram = self._to_float32(spectrogram)
        match self.config.input_format:
            case InputFormat.COMPLEX_SPECTRUM:
                self._require_complex_spectrogram(spectrogram, name="spectrogram")
                return self.pack_complex(spectrogram)
            case InputFormat.MAGNITUDE_SPECTRUM:
                return spectrogram.abs()
            case InputFormat.MAGNITUDE_PHASE:
                self._require_complex_spectrogram(spectrogram, name="spectrogram")
                magnitude = spectrogram.abs()
                phase = spectrogram / magnitude.clamp_min(1e-8)
                return torch.cat([magnitude, phase.real, phase.imag], dim=1)

    def waveform_to_input(self, waveform: Tensor) -> Tensor:
        return self.spectrogram_to_input(self.stft(waveform))

    def output_to_spectrogram(
        self,
        prediction: Tensor,
        *,
        reference_spectrogram: Tensor | None = None,
    ) -> Tensor:
        prediction = self._to_float32(prediction)
        reference_spectrogram = self._to_float32(reference_spectrogram)
        self._require_complex_spectrogram(
            reference_spectrogram,
            name="reference_spectrogram",
        )
        num_channels = self.waveform_channels(reference_spectrogram)

        match self.config.output_format:
            case OutputFormat.COMPLEX_SPECTRUM:
                return self.unpack_complex(prediction)
            case OutputFormat.COMPLEX_MASK:
                complex_mask = self.unpack_complex(prediction)
                return reference_spectrogram * complex_mask
            case OutputFormat.MAGNITUDE_SPECTRUM:
                if prediction.size(1) != num_channels:
                    raise ValueError(
                        "Magnitude spectrum prediction must match waveform channels, "
                        f"got {prediction.size(1)} and expected {num_channels}."
                    )
                magnitude = prediction.clamp_min(0.0)
                reference_magnitude = reference_spectrogram.abs()
                reference_phase = reference_spectrogram / reference_magnitude.clamp_min(1e-8)
                return reference_phase * magnitude.to(dtype=reference_phase.real.dtype)
            case OutputFormat.MAGNITUDE_MASK_PHASE_RESIDUAL:
                # https://arxiv.org/pdf/2109.05418
                if prediction.size(1) != num_channels * 4:
                    raise ValueError(
                        "Magnitude-mask phase-residual prediction must have four times waveform channels, "
                        f"got {prediction.size(1)} and expected {num_channels * 4}."
                    )
                (
                    magnitude_mask_logits, # \hat_{M}
                    magnitude_offset, # Q
                    phase_offset_real, # cos ∠B
                    phase_offset_imag, # sin ∠B
                ) = prediction.chunk(4, dim=1)

                reference_magnitude = reference_spectrogram.abs()
                magnitude = nn.functional.relu(
                    reference_magnitude * torch.sigmoid(magnitude_mask_logits)
                    + magnitude_offset
                )

                reference_phase = reference_spectrogram / reference_magnitude.clamp_min(1e-8)
                phase_offset = torch.complex(phase_offset_real, phase_offset_imag)
                phase_offset = phase_offset / phase_offset.abs().clamp_min(1e-8)
                phase = reference_phase * phase_offset

                return phase * magnitude

    def output_to_waveform(
        self,
        prediction: Tensor,
        *,
        reference_spectrogram: Tensor | None = None,
    ) -> Tensor:
       spectrogram = self.output_to_spectrogram(
           prediction=prediction,
           reference_spectrogram=reference_spectrogram,
       )
       return self.istft(spectrogram)

    @staticmethod
    def pack_complex(spectrogram: Tensor) -> Tensor:
        packed = torch.view_as_real(spectrogram)
        packed = packed.permute(0, 1, 4, 2, 3).contiguous()
        batch_size, num_channels, num_parts, num_freqs, num_frames = packed.shape
        return packed.view(batch_size, num_channels * num_parts, num_freqs, num_frames)

    @staticmethod
    def unpack_complex(packed: Tensor) -> Tensor:
        packed = packed.view(packed.size(0), -1, 2, packed.size(2), packed.size(3))
        packed = packed.permute(0, 1, 3, 4, 2).contiguous()
        return torch.view_as_complex(packed)
# EOF
