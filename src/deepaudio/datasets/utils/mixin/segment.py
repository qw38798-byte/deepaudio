import random
from pathlib import Path
from typing import Any

import torch
import torchaudio
from torch import nn, Tensor

from ..io import load_random_segment


class SegmentMixin:
    """
    A mixin class that provides common functionalities for audio datasets.

    This class provides methods to load audio segments from files, and to
    adjust the number of channels in the audio data to match the required
    number of channels.

    Attributes:
        num_channels (int): The required number of channels in the audio data.
        duration (float): The required duration of the audio segments in seconds.
        sample_rate (int): The required sample rate of the audio data.
    """
    num_channels: int
    duration: float
    sample_rate: int

    _EXT = "mp3"

    @property
    def num_frames(self):
        return int(self.duration * self.sample_rate)

    def match_channels(self, waveform: Tensor):
        """
        Adjust audio channels to match the required number of channels.

        Args:
            waveform: Input audio tensor of shape (channels, samples)

        Returns:
            Audio tensor with the correct number of channels
        """
        match self.num_channels:
            case 1:
                # For mono output, randomly select one channel from input
                axis = random.choice(range(waveform.size(0)))
                return waveform[axis][None, ...]
            case _:
                if self.num_channels == waveform.size(0):
                    # Channels already match
                    return waveform
                else:
                    # Assume input is mono, repeat to create multi-channel
                    waveform = waveform.mean(dim=0, keepdim=True)
                    return waveform.repeat(self.num_channels, 1)

    def load_segment(self, path: Path):
        waveform = load_random_segment(path, self.duration, self.sample_rate)
        return self.match_channels(waveform)

    def save_segment(self, waveform: Tensor, path: Path = None,):
        if path is None:
            path = "segment.mp3"

        torchaudio.save(
            path,
            waveform,
            sample_rate=self.sample_rate
        )

    def _random_index(self):
        return random.choice(range(len(self)))

    def _item_to_waveform(self, item: Any):
        if isinstance(item, tuple):
            waveform = item[0]
        elif isinstance(item, dict):
            waveform = item["waveform"]
        else:
            waveform = item

        assert isinstance(waveform, Tensor)
        return waveform

    def get_random_segment(self):
        waveform: Tensor = self._item_to_waveform(self[self._random_index()])
        assert waveform.ndim == 2
        while waveform.size(-1) < self.num_frames:
            n_pad = self.num_frames - waveform.size(-1)
            if n_pad >= waveform.size(-1):
                # Make sure we have enough meaningful waveform
                new_wav = self._item_to_waveform(self[self._random_index()])
                waveform = torch.cat((waveform, new_wav), dim=-1)
            else:
                waveform = nn.functional.pad(waveform, (0, n_pad))
        return waveform[:, :self.num_frames]

    def export(self, save_dir: Path = None, index: int = None):
        if save_dir is None:
            save_dir = f"assets"

        save_dir = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        if index is None:
            try:
                index = self._random_index()
            except:
                print("Dataset is empty or not indexed.")
                index = 0

        item = self[index]
        print(item)

        waveform = self._item_to_waveform(item)

        torchaudio.save(
            f"{save_dir}/example.mp3",
            waveform,
            sample_rate=self.sample_rate
        )
        print(f"Saved to {save_dir}/example.mp3")
# EOF
