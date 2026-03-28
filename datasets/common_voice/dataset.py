import pandas as pd
from typing import Literal, Optional
from pathlib import Path

from torch.utils.data import Dataset

from deepaudio.environ import COMMON_VOICE_DATASET_DIR

from ..utils import SegmentMixin
from ..types import SubsetName, DatasetName
from ..registry import DatasetRegistry


@DatasetRegistry.register(DatasetName.COMMON_VOICE)
class CommonVoice(SegmentMixin, Dataset):
    """
    _summary_

    >>> dataset = CommonVoice()
    >>> dataset[2]
    (tensor([[ 0.0000e+00,  4.3055e-14,  4.2891e-14,  ..., -1.2246e-06,
          -8.9482e-07,  2.6549e-06]]),
    32000,
    'He then moved to Berlin, where he graduated from the local university.',
    'common_voice_en_36705499.mp3')
    """
    def __init__(
        self,
        dataset_dir: Path = COMMON_VOICE_DATASET_DIR,
        language: Literal["en"] = "en",
        subset: Literal["train", "test", "validated"] | SubsetName = "train",
        num_channels: int = 1,
        duration: Optional[float] = None,
        sample_rate: int = 32000,
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "cv-corpus-24.0-2025-12-05" / language

        if subset in SubsetName:
            match subset:
                case SubsetName.TRAIN:
                    subset = "train"
                case SubsetName.TEST:
                    subset = "test"
                case SubsetName.VALID:
                    subset = "validated"

        tsc_path = self.dataset_dir / f"{subset}.tsv"
        self.df = pd.read_csv(tsc_path, sep="\t")

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        row = self.df.iloc[index]
        audio_path = row["path"]
        text = row["sentence"]

        file_path: Path = self.dataset_dir / "clips" / audio_path
        wav = self.load_segment(file_path)
        return wav, text, file_path.name
# EOF