import math
from typing import Dict

import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.pl_module.abc import LightningModuleAdapter

from deepaudio.utils.helper import AudioHelper
from deepaudio.module.audio.band import BandSplit, preset_bandwidth_list
from deepaudio.utils.patchifier import Patchifier2D

from deepaudio.model.protocol import Transformer


BEG = "beg"
END = "end"


class BSTBase(LightningModuleAdapter):
    model: Transformer
    def __init__(
        self,
        embed_dim: int = 64,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        n_fft: int = 2048,
        *args, **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.embed_dim = embed_dim
        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration

        assert n_fft == 2048, "Different n_fft may need different patch size that is not supported yet."

        self.helper = AudioHelper(
            num_channels=num_channels,
            sample_rate=sample_rate,
            duration=duration,
            n_fft=n_fft,
            use_mel=False,
        )

        self.bandwidth_list = preset_bandwidth_list(n_fft) # Origin

        # Condiser num_channels and complex (real, imag) parts.
        bandwidth_list = [ bandwidth * num_channels * 2 for bandwidth in self.bandwidth_list ]

        self.band_split = BandSplit(
            dim=self.embed_dim,
            dim_inputs=bandwidth_list,
        )

        # NOTE: In this case, spectrogram is arranged as (frames, frequencies)
        self.patchifier = Patchifier2D(
            patch_height=2, # Since the overlap ratio of STFT is typically 0.5
            patch_width=16,
        )

        self.named_embedding: Dict[str, Tensor] = nn.ParameterDict({
            BEG: nn.Parameter(torch.randn(self.embed_dim) / math.sqrt(self.embed_dim)),
            END: nn.Parameter(torch.randn(self.embed_dim) / math.sqrt(self.embed_dim)),
        })

    @property
    def example_input_array(self):
        return self.helper.example_input_array

    @property
    def hidden_size(self):
        return self.model.hidden_size

    def waveform_to_sequence(self, waveform: Tensor):
        spectrogram: Tensor = self.helper.spectrogram(waveform) # Complex

        band_spec = rearrange(torch.view_as_real(spectrogram), "b c f t s -> b t (f c s)")

        band_spec = self.band_split.forward(band_spec) # b t k d
        B, T, K, D = band_spec.shape

        begin = self.named_embedding[BEG].view(1, 1, 1, -1).expand(B, T, 1, -1)
        end = self.named_embedding[END].view(1, 1, 1, -1).expand(B, T, 1, -1)
        band_spec = torch.cat([begin, band_spec, end], dim=-2) # b t (k+2) d

        patches, grid_shape = self.patchifier.forward(
            rearrange(band_spec, "b t k d -> b d t k")
        )
        return patches, grid_shape
#