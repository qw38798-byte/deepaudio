from typing import Literal, Optional, Dict
from pathlib import Path

from deepaudio.environ import AUDIOSET_DATASET_DIR
from deepaudio.datasets.audioset import AudioSet

from ..abc import BaseDataModule


class AudioSetDM(BaseDataModule):
    def __init__(self,
        dataset_dir: Path = AUDIOSET_DATASET_DIR,
        return_label: bool = False,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
        **kwargs,
    ):
        super().__init__()

        self.datasets: Dict[Literal["train", "validation"], AudioSet] = {}

        for subset in ["train", "validation"]:
            self.datasets[subset] = AudioSet(
                dataset_dir=dataset_dir,
                subset=subset,
                return_label=return_label,
                num_channels=num_channels,
                duration=duration,
                sample_rate=sample_rate
            )

    @property
    def train_dataset(self):
        return self.datasets["train"]

    @property
    def val_dataset(self):
        return self.datasets["validation"]
#