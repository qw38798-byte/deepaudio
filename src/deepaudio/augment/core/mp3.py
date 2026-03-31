import warnings

import torch
from torch import Tensor, nn as nn
from einops import rearrange

from .types import AugmentType
from .registry import AugmentRegistry

try:
    from torchcodec.encoders import AudioEncoder
    from torchcodec.decoders import AudioDecoder

    @AugmentRegistry.register(AugmentType.MP3)
    class MP3(nn.Module):
        def __init__(
            self,
            sample_rate: int
        ):
            super().__init__()
            self.sample_rate = sample_rate

        def forward(self, waveform: Tensor):
            if waveform.ndim < 2:
                raise ValueError(f"Expected shape (..., channels, time), got {tuple(waveform.shape)}")

            *extra_dims, num_channels, num_frames = waveform.shape

            # Flatten leading dims, process each sample independently as (channels, time).
            x = rearrange(waveform, "... c t -> (...) c t")

            out_list: list[Tensor] = []
            for sample in x:
                try:
                    encoded = AudioEncoder(sample.cpu(), sample_rate=self.sample_rate).to_tensor(format="mp3")
                    decoded = AudioDecoder(
                        encoded,
                        sample_rate=self.sample_rate,
                        num_channels=num_channels,
                    ).get_all_samples().data
                except Exception as e:
                    warnings.warn(f"Failed to encode MP3: {e}, got {waveform.shape}")
                    decoded = sample

                out_list.append(decoded)

            return torch.stack(out_list, dim=0).view_as(waveform).to(waveform.device)

except ImportError:
    from torchaudio.io import AudioEffector
    warnings.warn(
        "torchcodec is not installed. Using torchaudio.io.AudioEffector instead. "
        "To install torchcodec, run `pip install torchcodec`."
    )

    @AugmentRegistry.register(AugmentType.MP3)
    class MP3(nn.Module):
        def __init__(
            self,
            sample_rate: int
        ):
            super().__init__()
            self.sample_rate = sample_rate
            self.effector = AudioEffector(format="mp3")

        def forward(self, waveform: Tensor):
            warnings.warn(
                "Augment MP3 with torchaudio.io.AudioEffector is deprecated. "
            )
            return waveform
# EOF
