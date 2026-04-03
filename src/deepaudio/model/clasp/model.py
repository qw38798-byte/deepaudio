import math
from dataclasses import dataclass
from collections import deque
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from einops import rearrange

from deepaudio.module import ActType, NormType, SkipMode

from .module import TemporalPath, TemporalPathes, SpectralDownsampler, SpectralUpsampler
from ..utils.spectral import (
    SpectralTransform,
    Config as SpectralConfig,
    InputFormat, OutputFormat
)


@dataclass
class Config:
    num_channels: int
    base_channels: int
    hidden_channels: tuple[int, ...]
    ratios: tuple[float, ...] = (0.4, 0.3, 0.2, 0.1)

    # Spectral Path
    strides: tuple[int, ...] = (1, 2, 4, 8)
    num_experts_per_section: tuple[int, ...] | int = 4
    positional_embedding: bool = True

    # Downsampler Only
    boundary_aware: bool = True

    # Upsampler Only
    skip_mode: SkipMode = SkipMode.NONE

    # Temporal Path
    num_layers_per_section: tuple[int, ...] = (4, 3, 2, 1)
    kernel_size: int = 3
    causal: bool = True
    residual_attention: Literal['eca', 'se'] | None = None
    segment_size: int | None  = None

    # Common
    norm_type: NormType = NormType.GROUP
    act_type: ActType = ActType.RELU

    # Feature
    spectral_config: SpectralConfig | None = None
    sources: tuple[str, ...] = ("vocals", "drums", "bass", "other")

    @property
    def common_kwargs(self):
        return dict(
            norm_type=self.norm_type,
            act_type=self.act_type,
        )

    @property
    def spectral_kwargs(self):
        return dict(
            strides=self.strides,
            num_experts_per_section=self.num_experts_per_section,
            positional_embedding=self.positional_embedding,
        )

    @property
    def downsampler_only_kwargs(self):
        return dict(
            boundary_aware=self.boundary_aware,
        )

    @property
    def upsampler_only_kwargs(self):
        return dict(
            skip_mode=self.skip_mode,
        )

    @property
    def temporal_common_kwargs(self):
        return dict(
            kernel_size=self.kernel_size,
            causal=self.causal,
            residual_attention=self.residual_attention,
            segment_size=self.segment_size,
        )

    @property
    def temporal_pathes_kwargs(self):
        return dict(
            num_layers_per_section=self.num_layers_per_section,
            **self.temporal_common_kwargs,
        )

    def __post_init__(self):
        if self.spectral_config is None:
            self.spectral_config = SpectralConfig.from_kwargs(
                input_format=InputFormat.COMPLEX_SPECTRUM,
                output_format=OutputFormat.MAGNITUDE_MASK_PHASE_RESIDUAL,
            )

        if len(self.ratios) == 0:
            raise ValueError("`ratios` must not be empty.")
        if len(self.ratios) != len(self.strides):
            raise ValueError(
                "Length mismatch: "
                f"len(ratios)={len(self.ratios)}, len(strides)={len(self.strides)}."
            )
        if len(self.num_layers_per_section) != len(self.strides):
            raise ValueError(
                "Length mismatch: "
                f"len(num_layers_per_section)={len(self.num_layers_per_section)}, "
                f"len(strides)={len(self.strides)}."
            )
        if any(stride <= 0 for stride in self.strides):
            raise ValueError(f"All strides must be positive, got {self.strides}.")
        if any((not math.isfinite(ratio)) or ratio <= 0 for ratio in self.ratios):
            raise ValueError(f"All ratios must be positive finite, got {self.ratios}.")
        if self.num_freqs <= 0:
            raise ValueError(f"`n_freqs` must be positive, got {self.num_freqs}.")

        self.ratios = tuple(ratio / sum(self.ratios) for ratio in self.ratios)

    @property
    def num_freqs(self) -> int:
        if self.spectral_config is None:
            raise RuntimeError("`spectral_config` must be initialized before reading `n_freqs`.")
        return self.spectral_config.stft_config.n_fft // 2 + 1

    def get_sections(self, num_freqs: int) -> tuple[int, ...]:
        if num_freqs <= 0:
            raise ValueError(f"`num_freqs` must be positive, got {num_freqs}.")

        min_sizes = self.strides
        min_total = sum(min_sizes)
        if min_total > num_freqs:
            raise ValueError(
                "Cannot satisfy minimum section sizes under current strides: "
                f"min_total={min_total}, num_freqs={num_freqs}, strides={self.strides}."
            )
        free = num_freqs - min_total
        target_extras = [free * ratio for ratio in self.ratios]
        extras = [int(target // unit) * unit for target, unit in zip(target_extras, self.strides)]
        used = sum(extras)
        remainder = free - used

        # Iteratively allocate remaining bins:
        # 1) smaller stride first (finer granularity),
        # 2) then prioritize the more under-allocated section.
        while remainder > 0:
            candidates = [i for i, unit in enumerate(self.strides) if unit <= remainder]
            if not candidates:
                # Cannot continue allocation, e.g., remainder=1 while all units are >=2.
                raise ValueError(
                    "Unable to construct sections that exactly sum to num_freqs with stride divisibility. "
                    f"num_freqs={num_freqs}, strides={self.strides}, ratios={self.ratios}, "
                    f"current_remainder={remainder}."
                )

            best_index = min(
                candidates,
                key=lambda i: (
                    self.strides[i],
                    -(target_extras[i] - extras[i]),
                    i,
                ),
            )
            extras[best_index] += self.strides[best_index]
            remainder -= self.strides[best_index]

        sections = tuple(min_size + extra for min_size, extra in zip(min_sizes, extras))

        if sum(sections) != num_freqs:
            raise RuntimeError(
                "Internal error while building sections: "
                f"sum(sections)={sum(sections)} != num_freqs={num_freqs}."
            )
        for section, stride in zip(sections, self.strides):
            if section % stride != 0:
                raise RuntimeError(
                    "Internal error: section is not divisible by stride: "
                    f"section={section}, stride={stride}."
                )
        return sections

    @property
    def num_layers(self) -> int:
        return len(self.hidden_channels)

    @property
    def num_sources(self) -> int:
        return len(self.sources)


class CLASP(nn.Module):
    # Causal Lightweight Adaptive Spectral Processing
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.sources = tuple(config.sources)

        self.spectral_transform = SpectralTransform(config.spectral_config)

        self.base_channels = config.base_channels

        self.in_proj = nn.Conv2d(
            in_channels=self.spectral_transform.input_channels(config.num_channels),
            out_channels=self.base_channels,
            kernel_size=1,
        )

        dims_in = [config.base_channels, *config.hidden_channels]
        dims_out = [*config.hidden_channels, config.base_channels]

        num_freqs = config.num_freqs

        self.enc_blocks = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for i, (dim_in, dim_out) in enumerate(zip(dims_in, dims_out)):
            sections = config.get_sections(num_freqs)

            enc_block = nn.ModuleDict(dict(
                downsampler=SpectralDownsampler(
                    in_channels=dim_in,
                    out_channels=dim_out,
                    sections=sections,
                    **config.common_kwargs,
                    **config.spectral_kwargs,
                    **config.downsampler_only_kwargs,
                ),
                temporal_pathes=TemporalPathes(
                    channels=dim_out,
                    **config.common_kwargs,
                    **config.temporal_pathes_kwargs,
                ),
                spectral_path=TemporalPath(
                    channels=dim_out,
                    num_layers=len(config.hidden_channels) - i,
                    **config.common_kwargs,
                    **config.temporal_common_kwargs,
                )
            ))
            self.enc_blocks.append(enc_block)

            dec_block = nn.ModuleDict(dict(
                upsampler=SpectralUpsampler(
                    in_channels=dim_out,
                    out_channels=dim_in,
                    **config.common_kwargs,
                    **config.spectral_kwargs,
                    **config.upsampler_only_kwargs,
                ),
                temporal_pathes=TemporalPathes(
                    channels=dim_in,
                    **config.common_kwargs,
                    **config.temporal_pathes_kwargs,
                ),
                spectral_path=TemporalPath(
                    channels=dim_in,
                    num_layers=len(config.hidden_channels) - i,
                    **config.common_kwargs,
                    **config.temporal_common_kwargs,
                )
            ))
            self.dec_blocks.append(dec_block)

            new_sections = [
                section // stride
                for section, stride in zip(sections, config.strides)
            ]
            num_freqs = sum(new_sections)

        self.out_proj = nn.Conv2d(
            in_channels=self.base_channels,
            out_channels=self.spectral_transform.output_channels(config.num_channels) * config.num_sources,
            kernel_size=1,
            bias=False,
        )

    @property
    def num_channels(self):
        return self.config.num_channels

    @property
    def num_sources(self):
        return self.config.num_sources

    @classmethod
    def from_kwargs(
        cls,
        *,
        num_channels: int = 2,
        base_channels: int = 64,
        hidden_channels: tuple[int, ...] = (128, 256, 512, 1024),
        ratios: tuple[float, ...] = (0.4, 0.3, 0.2, 0.1),
        strides: tuple[int, ...] = (1, 2, 4, 8),
        num_experts_per_section: tuple[int, ...] | int = 4,
        positional_embedding: bool = True,
        boundary_aware: bool = True,
        skip_mode: SkipMode = SkipMode.NONE,
        num_layers_per_section: tuple[int, ...] = (4, 3, 2, 1),
        kernel_size: int = 3,
        causal: bool = True,
        residual_attention: Literal["eca", "se"] | None = None,
        segment_size: int | None = None,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        sources: tuple[str, ...] = ("vocals", "drums", "bass", "other"),
        input_format: InputFormat | str = InputFormat.COMPLEX_SPECTRUM,
        output_format: OutputFormat | str = OutputFormat.MAGNITUDE_MASK_PHASE_RESIDUAL,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
    ) -> "CLASP":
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
        return cls(
            Config(
                num_channels=num_channels,
                base_channels=base_channels,
                hidden_channels=hidden_channels,
                ratios=ratios,
                strides=strides,
                num_experts_per_section=num_experts_per_section,
                positional_embedding=positional_embedding,
                boundary_aware=boundary_aware,
                skip_mode=skip_mode,
                num_layers_per_section=num_layers_per_section,
                kernel_size=kernel_size,
                causal=causal,
                residual_attention=residual_attention,
                segment_size=segment_size,
                norm_type=norm_type,
                act_type=act_type,
                spectral_config=spectral_config,
                sources=sources,
            )
        )

    @property
    def num_layers(self):
        return len(self.enc_blocks)

    def forward(self, waveform: Tensor):
        reference_spectrogram = self.spectral_transform.stft(waveform)
        input = self.spectral_transform.spectrogram_to_input(reference_spectrogram)
        # input_shape: N, C, F, T

        # in_proj
        input = self.in_proj(input)
        # input_shape: N, C, F, T

        skips = deque()

        # print("encoder: ", input.shape)

        for i in range(self.num_layers):
            N, *_, T = input.shape
            input = rearrange(input, "n c f t -> (n t) c f")
            skip_tensors = self.enc_blocks[i]["downsampler"].forward(input) # (n t) c f_i
            skips.append(skip_tensors)
            # print('enc_out: ', [skip_tensor.shape for skip_tensor in skip_tensors])

            section_tensors = [
                rearrange(section, "(n t) c f -> (n f) c t", n=N, t=T)
                for section in skip_tensors
            ]

            section_tensors = self.enc_blocks[i]["temporal_pathes"].forward(section_tensors)

            input = torch.cat(section_tensors, dim=0) # (n f) c t
            input = rearrange(input, "(n f) c t -> (n t) c f", n=N)
            input = self.enc_blocks[i]["spectral_path"].forward(input)
            input = rearrange(input, "(n t) c f -> n c f t", n=N)

        for i in range(self.num_layers):
            N, _, _, T = input.shape
            input = rearrange(input, "n c f t -> (n t) c f")
            skip_tensors = skips.pop()
            section_tensors = _split_as(input, skip_tensors)
            # print("dec in: ", [section_tensor.shape for section_tensor in section_tensors])
            section_tensors = self.dec_blocks[-(i+1)]["upsampler"].forward(section_tensors, skip_tensors)
            # print("dec out: ", [section_tensor.shape for section_tensor in section_tensors])

            section_tensors = [
                rearrange(section, "(n t) c f -> (n f) c t", n=N)
                for section in section_tensors
            ]

            section_tensors = self.dec_blocks[-(i+1)]["temporal_pathes"].forward(section_tensors)

            section_tensors = [
                rearrange(section, "(n f) c t -> (n t) c f", n=N)
                for section in section_tensors
            ]
            input = torch.cat(section_tensors, dim=-1) # (n t) c f
            input = self.dec_blocks[-(i+1)]["spectral_path"].forward(input)
            input = rearrange(input, "(n t) c f -> n c f t", n=N)

        prediction = self.out_proj(input)
        # print(prediction.shape)
        channels_per_source = self.spectral_transform.output_channels(self.num_channels)
        estimated_spectrograms = []
        for i in range(self.num_sources):
            estimated_spectrograms.append(
                self.spectral_transform.output_to_spectrogram(
                    prediction[
                        :,
                        i * channels_per_source:(i + 1) * channels_per_source,
                    ],
                    reference_spectrogram=reference_spectrogram,
                )
            )
        stacked_spectrograms = torch.cat(estimated_spectrograms, dim=1)
        waveforms = self.spectral_transform.istft(
            stacked_spectrograms,
            length=waveform.size(-1),
        )
        waveforms = rearrange(
            waveforms,
            "n (s c) t -> s n c t",
            s=self.num_sources,
            c=self.num_channels,
        )
        return {
            source: waveform
            for source, waveform in zip(self.sources, waveforms)
        }

def _split_as(
    input: Tensor,
    section_tensors: list[Tensor],
    dim: int = -1
):
    sections = [section_tensor.size(dim) for section_tensor in section_tensors]
    return input.split(sections, dim=dim)
# EOF
