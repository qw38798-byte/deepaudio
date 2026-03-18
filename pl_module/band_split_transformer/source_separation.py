import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.module.audio.band import BandConcat

from .base import BSTBase


class BST(BSTBase):
    def __init__(
        self, num_sources: int = 3, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.num_sources = num_sources

        self.out_projection = nn.LazyLinear(self.embed_dim)

        self.band_cat = BandConcat(
            dim=self.embed_dim,
            dim_outputs=[
                bandwidth * self.num_channels * num_sources * 2
                for bandwidth in self.bandwidth_list
            ]
        )

    def forward(self, waveform: Tensor):
        sequence, grid_shape = self.waveform_to_sequence(waveform=waveform)

        hidden_state = self.model.forward(sequence) # b t d

        if isinstance(hidden_state, tuple):
            hidden_state, *_ = hidden_state

        band_spec = self.patchifier.unpatchify(hidden_state, grid_shape) # b c t k

        band_spec = band_spec[..., 1:-1] # Remove BEG and END token
        spectrogram = self.out_projection(rearrange(band_spec, ("b c t k -> b t k c")))
        # b t (f n c s)
        spectrogram = self.band_cat(spectrogram)
        spectrogram = rearrange(
            spectrogram,
            "b t (f n c s) -> b n c f t s",
            n=self.num_sources, c=self.num_channels, s=2
        )
        spectrogram = torch.view_as_complex(spectrogram)

        prediction = self.helper.inverse_spectrogram(spectrogram) # b n c t
        return prediction

    def training_step(self, batch, *_):
        waveform = batch

