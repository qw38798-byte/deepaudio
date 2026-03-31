import warnings
import random
from typing import Optional, List
from pathlib import Path

import seaborn as sns
import json
import pandas as pd
import torch
from torch.utils.data import Dataset

from deepaudio.environ import AUDIOSET_DATASET_DIR
from deepaudio.datasets.utils import SegmentMixin
from deepaudio.protocol.dataset import DatasetName, SubsetName

from ..utils import SegmentMixin, DatasetRegistry


@DatasetRegistry.register(DatasetName.AUDIOSET)
class AudioSet(SegmentMixin, Dataset):
    """
    This is a restructured and consolidated version of the AudioSet dataset.
    AudioSet is a large scale dataset of manually annotated audio events created by Google Research.
    The dataset consists of audio clips extracted from YouTube videos,
    each labeled with one or more sound event categories from the AudioSet ontology.

    This particular dataset was created by merging and reorganizing two separate AudioSet downloads (train and validation sets) into a single, clean dataset with an 80:20 train/validation split.
    All audio files are verified to exist, and label information has been expanded from label IDs to human readable label names for easier use.

    >>> dataset = AudioSet()
    >>> dataset[0]
    (tensor([[-0.0494, -0.0359, -0.0185,  ..., -0.0085, -0.0099,  0.0022],
         [-0.0546, -0.0711, -0.0709,  ..., -0.0240, -0.0250, -0.0236]]),
    44100,
    'Music;Flap;Speech',
    '38GlRi84NJo.wav')
    """
    def __init__(
        self,
        dataset_dir: Path = AUDIOSET_DATASET_DIR,
        subset: SubsetName = SubsetName.TRAIN,
        return_label: bool = False,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "audioset"

        match subset:
            case SubsetName.VALID:
                subset = "validation"

        self.csv_path = self.dataset_dir / f"{subset}.csv"
        self.df = pd.read_csv(self.csv_path)

        self.return_label = return_label
        self.label_id_to_index = {}
        self.read_ontology()

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def read_ontology(self):
        if self.return_label:
            with open(Path(__file__).parent / "ontology.json", "r") as f:
                self.ontology = json.load(f)

            num_classes = len(self.ontology)
            assert num_classes == self.num_classes

            for i, info in enumerate(self.ontology):
                self.label_id_to_index[info["id"]] = i

    @property
    def num_classes(self):
        return 632

    def to_tensor_label(self, label_ids: str):
        label_ids = label_ids.split(",")
        label_index = torch.tensor([self.label_id_to_index[i] for i in label_ids])
        label = torch.zeros(self.num_classes, dtype=torch.long)
        label[label_index] = 1
        return label

    def to_readable_label(self, label: torch.Tensor):
        label_index = label.nonzero().flatten()
        label_name = [self.ontology[i]["name"] for i in label_index]
        return ",".join(label_name)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        row = self.df.iloc[index]
        audio_path = row["audio_path"]

        file_path: Path = self.dataset_dir / audio_path

        try: # May contain corrupted files
            waveform = self.load_segment(file_path)
        except Exception as e:
            warnings.warn(f"Failed to load {file_path}: {e}, return a random item.")
            index = random.choice(range(len(self)))
            return self[index]

        if self.return_label:
            if self.duration is not None and self.duration != 10.:
                warnings.warn(
                    "Label is not accurate since the duration is less than 10.0 seconds, "
                    f"got: {self.duration} s."
                )
            label = self.to_tensor_label(row["label_ids"])
            return waveform, label
        else:
            return waveform

    def plot(
        self,
        label_list: List[int] = None,
    ):
        if label_list is None:
            label_list = range(self.num_classes)

        label_counts = {}
        for i in range(len(self)):
            row = self.df.iloc[i]
            label_ids = row["label_ids"]
            label_ids = label_ids.split(",")
            label_indices = [self.label_id_to_index[i] for i in label_ids]

            for label_index in label_indices:
                if label_index in label_list:
                    if label_index not in label_counts.keys():
                        label_counts[label_index] = 0
                    label_counts[label_index] += 1

        df = pd.DataFrame(list(label_counts.items()), columns=['Label', 'Count'])

        sns.barplot(df, x="Label", y="Count")
# EOF