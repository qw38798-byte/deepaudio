import math
import torch
from dataclasses import dataclass

import numpy as np
from torch import nn, Tensor
from torch.nn import functional as F
from torchaudio.transforms import Spectrogram
from einops import rearrange


@dataclass
class STFTOutput:
    spectrogram: Tensor
    mean_t: Tensor
    std_t: Tensor
    mean: Tensor
    std: Tensor
    length: int
    origin: Tensor | None = None


def pad1d(x: torch.Tensor, paddings: tuple[int, int], mode: str = 'constant', value: float = 0.):
    """Tiny wrapper around F.pad, just to allow for reflect padding on small input.
    If this is the case, we insert extra 0 padding to the right before the reflection happen."""
    x0 = x
    length = x.shape[-1]
    padding_left, padding_right = paddings
    if mode == 'reflect':
        max_pad = max(padding_left, padding_right)
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            extra_pad_right = min(padding_right, extra_pad)
            extra_pad_left = extra_pad - extra_pad_right
            paddings = (padding_left - extra_pad_left, padding_right - extra_pad_right)
            x = F.pad(x, (extra_pad_left, extra_pad_right))
    out = F.pad(x, paddings, mode, value)
    assert out.shape[-1] == length + padding_left + padding_right
    assert (out[..., padding_left: padding_left + length] == x0).all()
    return out


def _stft(x: Tensor, n_fft: int = 512, hop_length: int = None, pad: int = 0):
    *other, length = x.shape
    x = x.reshape(-1, length)
    z = torch.stft(
        x,
        n_fft * (1 + pad),
        hop_length or n_fft // 4,
        window=torch.hann_window(n_fft).to(x),
        win_length=n_fft,
        normalized=True,
        center=True,
        return_complex=True,
        pad_mode='reflect'
    )
    _, freqs, frame = z.shape
    return z.view(*other, freqs, frame)


def _istft(
    x: Tensor,
    n_fft: int,
    hop_length: int = None,
    pad: int = 0
):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)

    spec = torch.view_as_complex(
        rearrange(x, "... (c p) f t -> ... c f t p", p=2).contiguous()
    )
    spec = spec.squeeze(0)
    spec = F.pad(spec, (0, 0, 0, 1))
    return torch.istft(
        spec,
        n_fft * (1 + pad),
        hop_length or n_fft // 4,
        window=torch.hann_window(n_fft).to(x),
        win_length=n_fft,
        normalized=True,
        center=True,
    )


class Preprocessor(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.n_fft = 4096
        self.hop_length = 1024

        self.stft = Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            center=True,
            normalized=True,
            power=None
        )

    def stft(self, x: Tensor):
        if x.ndim != 3:
            raise ValueError(f"Expect x of shape (N, C, L), got {x.shape}")

        origin = x
        mean_t = x.mean(dim=(1, 2), keepdim=True)
        std_t = x.std(dim=(1, 2), keepdim=True)
        length = x.size(-1)

        if x.size(-1) != 11 * 44100:
            raise ValueError(f"Expected `x` be 11 seconds with 44100 Hz, got {tuple(x.shape)}.")

        self.hop_length = self.hop_length
        self.n_fft = self.n_fft
        assert self.hop_length == self.n_fft // 4
        L = int(math.ceil(x.shape[-1] / self.hop_length))
        pad = self.hop_length // 2 * 3
        x = pad1d(x, (pad, pad + L * self.hop_length - x.shape[-1]), mode="reflect")
        # final length: 2 * pad + L * self.hop_length = (L + 3) * self.hop_length

        z = _stft(x, self.n_fft, self.hop_length)[..., :-1, :]
        assert z.shape[-1] == L + 4, (z.shape, x.shape, L)
        z = z[..., 2: 2 + L] # L

        z = torch.view_as_real(z)
        z = rearrange(z, "b c f t p -> b (c p) f t")

        mean = z.mean(dim=(1, 2, 3), keepdim=True)
        std = z.std(dim=(1, 2, 3), keepdim=True)
        z = (z - mean) / (1e-5 + std)

        return STFTOutput(
            spectrogram=z,
            mean_t=mean_t,
            std_t=std_t,
            mean=mean,
            std=std,
            length=length,
            origin=origin,
        )

    def istft(self, x: Tensor, stft_output: STFTOutput):
        x = x * stft_output.std + stft_output.mean
        # print(x.shape)
        x = _istft(x, self.n_fft, self.hop_length)
        return x # + stft_output.origin[..., :x.size(-1)]
# EOF