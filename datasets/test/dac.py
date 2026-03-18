import yaml
import random
import pickle
from pathlib import Path
from typing import Literal, Dict, Any

import lmdb
import torch
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset

from deepaudio import environ


SPEECH = "speech"
MUSIC = "music"
ENV = "env"


def match_channels(waveform: Tensor, num_channels: int):
    """
    Adjust audio channels to match the required number of channels.

    Args:
        waveform: Input audio tensor of shape (channels, samples)

    Returns:
        Audio tensor with the correct number of channels
    """
    match num_channels:
        case 1:
            # For mono output, randomly select one channel from input
            axis = random.choice(range(waveform.size(0)))
            return waveform[axis][None, ...]
        case _:
            if num_channels == waveform.size(0):
                # Channels already match
                return waveform
            else:
                # Assume input is mono, repeat to create multi-channel
                # assert waveform.size(0) == 1, f"shape: {waveform.shape}"
                waveform = waveform[:1]
                return waveform.repeat(num_channels, 1)


class DAC(Dataset):
    def __init__(
        self,
        root: Path = f"{environ.DAC_WORKSPACE}/dac/test",
        subsets: Literal["speech", "music", "env"] = None,
        num_channels: int = 2,
    ):
        super().__init__()

        self.root = Path(root)

        self.env = None

        with open(self.root / "config.yaml", "r") as f:
            self.config_dict: Dict[str, Any] = yaml.safe_load(f)

        if subsets is None:
            subsets = [SPEECH, MUSIC, ENV]
        self.subsets = subsets

        self.num_channels = num_channels

    def init_env(self):
        if self.env is None:
            self.env = lmdb.Environment(
                path=str(self.root).encode(),
                max_dbs=3,
                readonly=True,
            )
            self.dbs = {
                subset: self.env.open_db(subset.encode())
            for subset in self.subsets
            }

    @property
    def sample_rate(self):
        return self.config_dict["sample_rate"]

    def __len__(self):
        return 1000

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self)}")

        self.init_env()
        waveforms = []
        for subset in self.subsets:
            with self.env.begin(db=self.dbs[subset], write=False) as txn:
                key = f"{index}"
                value = txn.get(key.encode())
            waveform = pickle.loads(value)
            waveform = match_channels(waveform, self.num_channels).clamp(-1., 1.)
            waveforms.append(waveform)
        return torch.stack(waveforms)

    def export(self, save_dir: Path = None):
        if save_dir is None:
            save_dir = "dac_test_assets"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        waveforms = self[0]
        for i, domain in enumerate(["speech", "music", "environ"]):
            torchaudio.save(
                f"{save_dir}/{domain}.wav",
                waveforms[i], sample_rate=self.sample_rate
            )
# EOF