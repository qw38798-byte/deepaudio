import math
from typing import Tuple, Literal

import torch
import torchaudio.functional as F
from torch import Tensor, nn

from .types import AugmentType
from .registry import AugmentRegistry


def _uniform(min: float, max: float, device: torch.device):
    return (max - min) * torch.rand(1, device=device) + min


@AugmentRegistry.register(AugmentType.SWAP_CHANNELS)
class SwapChannels(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, audio: Tensor):
        # audio: ... c t
        return audio.flip(-2)


@AugmentRegistry.register(AugmentType.REVERB)
class Reverb(nn.Module):
    def __init__(
        self,
        sample_rate: int,
        delay: float | Tuple[float, float],
        decay: float | Tuple[float, float],
    ):
        # float will be interpreted as (0, float)
        super().__init__()
        self.sample_rate = sample_rate

        if isinstance(delay, float):
            if delay < 0:
                raise ValueError("Reverb delay must be non-negative")
            delay = (0, delay)
        if isinstance(decay, float):
            if decay < 0:
                raise ValueError("Reverb decay must be non-negative")
            decay = (0, decay)

        self.delay: Tuple[float, float] = delay
        self.decay: Tuple[float, float] = decay

    def forward(self, audio: torch.Tensor):
        device = audio.device
        delay = _uniform(*self.delay, device=device)
        decay = _uniform(*self.decay, device=device)

        delay_samples = int(delay * self.sample_rate)
        if delay_samples <= 0:
            return audio + audio * decay
        if delay_samples >= audio.size(-1):
            return audio

        echo = torch.zeros_like(audio)
        echo[..., delay_samples:] = audio[..., : -delay_samples] * decay
        return audio + echo


@AugmentRegistry.register(AugmentType.NOISE)
class Noise(nn.Module):
    """ Add Gaussian noise to waveform given SNR.

    Args:
        snr (float | Tuple[float]): Signal-to-noise ratio.
    """

    def __init__(self, snr: float | Tuple[float, float]):
        super().__init__()
        if isinstance(snr, float):
            snr = (0, snr) if  snr >= 0 else (snr, 0)
        self.snr: Tuple[float, float] = snr

    def forward(self, audio: torch.Tensor):
        device = audio.device
        snr = _uniform(*self.snr, device=device)
        noise = torch.randn_like(audio)
        snr = snr * torch.ones(audio.shape[:-1], device=device)
        return F.add_noise(audio, noise, snr)


@AugmentRegistry.register(AugmentType.GAIN)
class Gain(nn.Module):
    r"""Adjust volume of waveform.

    .. devices:: CPU CUDA

    .. properties:: Autograd TorchScript

    Args:
        gain (float): Interpreted according to the given gain_type:
            If ``gain_type`` = ``amplitude``, ``gain`` is a positive amplitude ratio.
            If ``gain_type`` = ``power``, ``gain`` is a power (voltage squared).
            If ``gain_type`` = ``db``, ``gain`` is in decibels.
        gain_type (str, optional): Type of gain. One of: ``amplitude``, ``power``, ``db`` (Default: ``amplitude``)

    Example
        >>> waveform, sample_rate = torchaudio.load("test.wav", normalize=True)
        >>> transform = transforms.Vol(gain=0.5, gain_type="amplitude")
        >>> quieter_waveform = transform(waveform)
    """

    def __init__(
        self,
        gain: float | Tuple[float, float],
        gain_type: Literal["amplitude", "power", "db"] = "amplitude"
    ):
        super().__init__()

        if isinstance(gain, (int, float)):
            gain = float(gain)
            gain = (gain, gain)
        self.gain: Tuple[float, float] = tuple(gain)
        self.gain_type = str(gain_type).lower()

        if self.gain_type in ["amplitude", "power"] and self.gain[0] < 0:
            raise ValueError("If gain_type = amplitude or power, gain must be positive.")

    def forward(self, waveform: Tensor) -> Tensor:
        r"""
        Args:
            waveform (Tensor): Tensor of audio of dimension `(..., time)`.

        Returns:
            Tensor: Tensor of audio of dimension `(..., time)`.
        """
        gain = _uniform(*self.gain, waveform.device).item()

        if self.gain_type == "amplitude":
            waveform = waveform * gain

        if self.gain_type == "db":
            waveform = F.gain(waveform, gain)

        if self.gain_type == "power":
            waveform = F.gain(waveform, 10 * math.log10(max(gain, 1e-12)))

        return torch.clamp(waveform, -1, 1)
