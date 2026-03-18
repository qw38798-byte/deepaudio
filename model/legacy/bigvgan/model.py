# Origin: https://github.com/NVIDIA/BigVGAN
from typing import ClassVar, Dict, Any

import bigvgan
import torch
import torch.nn as nn
from torchaudio.transforms import MelSpectrogram
from torch import Tensor
from einops import rearrange

from deepaudio.model.protocol.codec import Codec, EncodeOutput

from .mel import get_mel_spectrogram


class BigVGAN(nn.Module, Codec):
    """ waveform: (2, 44100) -> mel_spectrogram: (2, 128, 86)

    BigVGAN (122.2M)
    └── model=BigVGAN (122.2M)
    │ └── conv_pre=Conv1d (1.4M)
    │ ├── ups=ModuleList (21.6M)
    │ ├── resblocks=ModuleList (99.1M)
    │ ├── activation_post=Activation1d (48)
    │ ├── conv_post=Conv1d (168)
    ├── mel_spec=MelSpectrogram
    │ └── spectrogram=Spectrogram
    │ ├── mel_scale=MelScale

    Results
    =========================================================
    color_your_night:
        - uSDR: -1.5897
        - Si-SNR: -28.6065
        - STFT: -2.2057
        - MEL: 660.4902
    """
    # Default parameters for 44khz_128band_512x
    _DEFAULT_MEL_KWARGS: ClassVar[Dict[str, Any]] = dict(
        sample_rate=44100,
        n_fft=2048,
        win_length=2048,
        hop_length=512,
        n_mels=128,
        pad=768,
        center=False,
        power=1,
        norm="slaney",
        mel_scale="slaney"
    )

    def __init__(
        self,
        model_path: str = f"nvidia/bigvgan_v2_44khz_128band_512x",
        remove_weight_norm: bool = True,
        use_torch_mel: bool = False,
        **mel_kwargs
    ):
        super().__init__()

        self.model = bigvgan.BigVGAN.from_pretrained(
            model_path,
            use_cuda_kernel=False
        )

        if remove_weight_norm:
            self.model.remove_weight_norm()

        self.mel_spectrogram = MelSpectrogram(**(self._DEFAULT_MEL_KWARGS | mel_kwargs))
        self.use_torch_mel = use_torch_mel
        self.eval()

    def transform(self, waveform: Tensor):
        assert waveform.ndim == 2 or waveform.ndim == 3

        is_reshaped = False
        if waveform.ndim == 3:
            is_reshaped = True
            num_channels = waveform.size(1)
            waveform = rearrange(waveform, "b c t -> (b c) t")
        # sdr: -2.86
        if self.use_torch_mel:
            mel_spec = self.mel_spectrogram(waveform)
            mel_spec = torch.log(torch.clamp(mel_spec, min=1e-5))
        else:
            mel_spec = self._transform(waveform)

        if is_reshaped:
            mel_spec = rearrange(mel_spec, "(b c) f t -> b c f t", c=num_channels)
        return mel_spec

    def _transform(self, raw_audio: Tensor):
        # (batch_size, time)
        return get_mel_spectrogram(raw_audio, self.model.h)

    def encode(self, waveform: Tensor):
        z = self.transform(waveform)
        if z.ndim == 4:
            z = rearrange(z, "b c f t -> (b c) f t")
        return EncodeOutput(z=z)

    def decode(self, z: Tensor) -> Tensor:
        # Depad
        return self.model(z) # (b c) t

    @property
    def num_channels(self):
        return 1
#