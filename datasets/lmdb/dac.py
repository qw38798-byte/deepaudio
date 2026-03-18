import random
from pathlib import Path

from torch.utils.data import Dataset

from deepaudio.environ import DEFAULT_WORKSPACE
from deepaudio.module.audio import AudioAugment, create_augment, PRESET

from .anonymous import Anonymous
from .attributed import Attributed
from .types import DATASET

SPEECH = "speech"
MUSIC = "music"
ENV = "env"


class DAC(Dataset):
    """
    **Data Sources**
    - Speech:
        - DAPS: sample rate 44kHz, 21 GB
        - DNS4:
        - Common_Voice: sample rate 32kHz, 87.74 GB
        - VCTK: sample rate 8kHz, 11 GB

    - Music:
        - MUSDB: sample rate 44kHz, 19 + 11 = 30 GB
        - Jamendo: sample rate 44kHz, 681 GB

    - Environmental:
        - AudioSet: sample rate 44kHz, 45 GB

    **Balanced Data Sampling**
    - At least one full-band item is sampled.
    - Equal number of items from each domain.
    """
    def __init__(
        self,
        root: Path = f"{DEFAULT_WORKSPACE}",
        num_channels: int = 2,
        augment: AudioAugment = None,
    ):
        super().__init__()
        self.root = root
        self.num_channels = num_channels
        if augment is None:
            augment = create_augment(sample_rate=44100, task=PRESET.CODEC)
        self.augment = augment

        self.dataset_list = {
            SPEECH: [],
            MUSIC: [DATASET.MUSDB_HQ, DATASET.JAMENDO],
            ENV: [DATASET.AUDIOSET],
        }

        self.fullband_list = {
            SPEECH: [],
            MUSIC: [DATASET.MUSDB_HQ, DATASET.JAMENDO],
            ENV: [DATASET.AUDIOSET],
        }

        self.daps = Anonymous(
            root=self.get_sub_root(DATASET.DAPS),
            num_channels=self.num_channels,
        )

        self.musdb = Attributed(
            root=self.get_sub_root(DATASET.MUSDB_HQ),
            num_channels=self.num_channels,
        )

    def __getitem__(self, index: int):
        # Choose a full-band domain
        fullband_index = random.randint(0, 2)

        segments = []

        for i in range(3):
            if i == fullband_index:
                # Item from full-band domain
                dataset = random.choice(self.fullband_list[i])
            else:
                # Item from other domains
                dataset = random.choice(self.dataset_list[i])

    def get_sub_root(self, dataset: DATASET):
        return self.root / dataset

    def load_anonymous(self, dataset: DATASET):
        ...

    def load_attributed(self):
        ...
# EOF