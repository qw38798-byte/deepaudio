import yaml
import random
from pathlib import Path
from typing import Dict

import torchaudio

from deepaudio.environ import DEFAULT_WORKSPACE

from .base import Base


class Attributed(Base):
    def __init__(
        self,
        root: Path = f"{DEFAULT_WORKSPACE}/lmdb",
        source_to_index: Dict[str, int] = None,
        num_channels: int = 2,
    ):
        super().__init__(root=root, num_channels=num_channels)

        # Load main configuration file
        with open(self.root / "config.yaml", "r") as f:
            self.config = yaml.safe_load(f)
        # Load profile (metadata about available samples)
        with open(f"{self.root}/profile.yaml", "r") as f:
            self.profile: Dict[str, Dict[str, int]] = yaml.safe_load(f)
        # Create sorted list of all available track names
        self.name_list = sorted(list(self.profile.keys()))
        self.source_to_index = source_to_index

    def __len__(self):
        return self._iters

    def __getitem__(self, _: int):
        name = random.choice(self.name_list)
        source_list = sorted(self.profile[name].keys())
        source_index = random.randint(0, len(source_list))
        return self.load(name, source_list, source_index)

    def load(self, name, source_list, source_index):
        if source_index < len(source_list):
            source = source_list[source_index]
            id = random.choice(range(self.profile[name][source]))
            key = f"{name}_{source}_{id}"
            waveform = self._get(key)
            if self.source_to_index is not None:
                source_index = self.source_to_index[source]
            else:
                source_index = source
        else:
            waveform = 0
            for i in range(len(self.profile[name].keys())):
                source = source_list[i]
                id = random.choice(range(self.profile[name][source]))
                key = f"{name}_{source}_{i}"
                waveform += self._get(key)
            if self.source_to_index is not None:
                source_index = -1
            else:
                source_index = "mixture"
        return self._match_channels(waveform), source_index

    def export(self, save_dir: str = None):
        """
        Export sample audio files for each label to disk.

        Args:
            save_dir: Directory to save exported audio files
            patience: Number of attempts to find a sample for each label
        """
        if save_dir is None:
            save_dir = "attributed_assets"

        save_dir: Path = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        name = self.name_list[0]
        source_list = sorted(self.profile[name].keys())
        self._print(f"Loading {name} consisting of {source_list}...")

        for i in range(len(source_list)):
            waveform = self.load(name, source_list, i)
            torchaudio.save(
                f"{save_dir}/{source_list[i]}.{self._ext}",
                waveform,
                sample_rate=self.config["sample_rate"]
            )

        waveform = self.load(name, source_list, len(source_list))
        torchaudio.save(
            f"{save_dir}/mixture.{self._ext}",
            waveform,
            sample_rate=self.config["sample_rate"]
        )
# EOF