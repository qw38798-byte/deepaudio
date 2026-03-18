import yaml
import random
from pathlib import Path
from typing import Dict

from deepaudio.environ import DEFAULT_WORKSPACE

from .base import Base


class Anonymous(Base):
    def __init__(
        self,
        root: Path = f"{DEFAULT_WORKSPACE}/lmdb",
        num_channels: int = 2,
    ):
        super().__init__(root=root, num_channels=num_channels)

        # Load main configuration file
        with open(self.root / "config.yaml", "r") as f:
            self.config = yaml.safe_load(f)
        # Load profile (metadata about available samples)
        with open(f"{self.root}/profile.yaml", "r") as f:
            self.profile: Dict[str, int] = yaml.safe_load(f)
        # Create sorted list of all available track names
        self.name_list = sorted(list(self.profile.keys()))

    def __len__(self):
        return self._iters

    def __getitem__(self, _: int):
        name = random.choice(self.name_list)
        id = random.choice(range(self.profile[name]))
        key = f"{name}_{id}"
        waveform = self._get(key)
        return self._match_channels(waveform)
# EOF