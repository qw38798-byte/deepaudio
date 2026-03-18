from typing import Literal

import torch
from torch import nn, Tensor

from deepaudio.utils.patchifier import Patchifier2D
from deepaudio.module.embedding import SinusoidalEmbedding
from deepaudio.utils.helper import AudioHelper
from deepaudio.pl_module.abc import LightningModuleAdapter

from deepaudio.model.protocol import Transformer


class ASTBase(LightningModuleAdapter):
    model: Transformer

    @property
    def hidden_size(self):
        return self.model.hidden_size

    @property
    def mel_spectrogram(self):
        return self.helper.mel_spectrogram

    @property
    def spectrogram(self):
        return self.helper.spectrogram

    @property
    def example_input_array(self):
        return self.helper.example_input_array

    def __init__(
        self,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        patch_height: int = 16,
        patch_width: int = 16,
        input_strategy: Literal["patch", "frame"] = "patch",
        learnable_positional_embedding: bool = True,
        # BigVGAN settings: bigvgan_v2_44khz_128band_512x
        n_fft: int = 2048,
        win_length: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        pad=768,
        center=False,
        power=1,
        norm="slaney",
        mel_scale="slaney",
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.helper = AudioHelper(
            num_channels=num_channels,
            sample_rate=sample_rate,
            duration=duration,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            pad=pad,
            center=center,
            power=power,
            norm=norm,
            mel_scale=mel_scale
        )

        match input_strategy:
            case "patch":
                self.patchifier = Patchifier2D(patch_height, patch_width)
            case "frame":
                assert patch_height is None and patch_width is None
                self.patchifier = Patchifier2D(self.mel_spectrogram.n_mels, 2)
            case _:
                raise ValueError(f"unsupported input strategy: {input_strategy}")

        self.linear_projection = nn.LazyLinear(self.model.hidden_size)

        self.positional_embedding = SinusoidalEmbedding(
            hidden_size=self.model.hidden_size,
            learnable=learnable_positional_embedding
        )
        self.input_strategy = input_strategy

    @property
    def patch_dim(self):
        return self.patchifier.patch_size * self.helper.num_channels

    @property
    def patch_shape(self):
        return self.patchifier.patch_shape

    def waveform_to_spectrogram(self, waveform: Tensor):
        spectrogram: Tensor = self.mel_spectrogram(waveform)
        # spectrogram: B, C, F, T

        # Original normalization
        # dim = (2, 3)
        # spectrogram = (spectrogram + 1.).log10()
        # spectrogram = (spectrogram - spectrogram.mean(dim=dim, keepdim=True)) / (1e-8 + spectrogram.std(dim=dim, keepdim=True))
        # return spectrogram

        # BigVGAN normalization
        return torch.log(spectrogram.clamp(min=1e-5))

    def forward(self, waveform: Tensor):
        spectrogram = self.waveform_to_spectrogram(waveform) # B, C, F, T

        sequence, grid_shape = self.patchifier.forward(spectrogram) # B, T, C
        hidden_state = self.linear_projection(sequence) # B, T, D

        positional_embedding = self.positional_embedding.forward(hidden_state)
        hidden_state = hidden_state + positional_embedding

        hidden_state, *_ = self.model.forward(hidden_state) # B, T, D
        return hidden_state, grid_shape
# EOF