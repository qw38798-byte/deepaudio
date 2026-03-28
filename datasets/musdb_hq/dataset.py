# Modified from: torchaudio/datasets/musdb_hq.py

import os
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Literal

import torch
from torch.utils.data import Dataset
from torchaudio._internal import download_url_to_file
from torchaudio.datasets.utils import _extract_zip

from deepaudio.environ import MUSDBHQ_DATASET_DIR
from deepaudio.utils.detector import SilentDetector
from deepaudio.protocol.dataset import (
    AudioDataset,
    MetadataKey,
    Bundle,
    SampleSchema,
)

from ..utils import SegmentMixin, RandomSampleMixin
from ..types import SubsetName, DatasetName
from ..registry import DatasetRegistry


_URL = "https://zenodo.org/record/3338373/files/musdb18hq.zip"
_CHECKSUM = "baac80d0483c61d74b2e5f3be75fa557eec52898339e6aa45c1fa48833c5d21d"
_EXT = ".wav"
_SAMPLE_RATE = 44100
_VALIDATION_SET = [
    "Actions - One Minute Smile",
    "Clara Berry And Wooldog - Waltz For My Victims",
    "Johnny Lokke - Promises & Lies",
    "Patrick Talbot - A Reason To Leave",
    "Triviul - Angelsaint",
    "Alexander Ross - Goodbye Bolero",
    "Fergessen - Nos Palpitants",
    "Leaf - Summerghost",
    "Skelpolu - Human Mistakes",
    "Young Griffo - Pennies",
    "ANiMAL - Rockshow",
    "James May - On The Line",
    "Meaxic - Take A Step",
    "Traffic Experiment - Sirens",
]


@DatasetRegistry.register(DatasetName.MUSDB_HQ)
class MUSDB_HQ(SegmentMixin, RandomSampleMixin, Dataset, AudioDataset):
    """*MUSDB_HQ* :cite:`MUSDB18HQ` dataset.

    Args:
        root (str or Path): Root directory where the dataset's top level directory is found
        subset (str): Subset of the dataset to use. Options: [``"train"``, ``"test"``].
        sources (List[str] or None, optional): Sources extract data from.
            List can contain the following options: [``"bass"``, ``"drums"``, ``"other"``, ``"mixture"``, ``"vocals"``].
            If ``None``, dataset consists of tracks except mixture.
            (default: ``None``)
        split (str or None, optional): Whether to split training set into train and validation set.
            If ``None``, no splitting occurs. If ``train`` or ``validation``, returns respective set.
            (default: ``None``)
        download (bool, optional): Whether to download the dataset if it is not found at root path.
            (default: ``False``)
    """
    schema = SampleSchema.STACKED
    AVAILABLE_SOURCES = {"bass", "drums", "other", "vocals"}

    def __init__(
        self,
        root: Union[str, Path] = MUSDBHQ_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
        sources: Optional[List[str]] = None,
        split: Optional[str] = None,
        download: bool = False,
        *,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = _SAMPLE_RATE,
        use_silent_dector: bool = True,
        max_retries: int = 10
    ) -> None:
        super().__init__()

        self.sources = self.AVAILABLE_SOURCES if not sources else sources
        self.source_to_index = {
            source: i for i, source in enumerate(self.sources)
        }
        self.split = split

        basename = os.path.basename(_URL)
        archive = os.path.join(root, basename)
        basename = basename.rsplit(".", 2)[0]

        if subset not in ["test", "train"]:
            raise ValueError("`subset` must be one of ['test', 'train']")
        if self.split is not None and self.split not in ["train", "validation"]:
            raise ValueError("`split` must be one of ['train', 'validation']")
        base_path = os.path.join(root, basename)
        self._path = os.path.join(base_path, subset)
        if not os.path.isdir(self._path):
            if not os.path.isfile(archive):
                if not download:
                    raise RuntimeError("Dataset not found. Please use `download=True` to download")
                download_url_to_file(_URL, archive, hash_prefix=_CHECKSUM)
            os.makedirs(base_path, exist_ok=True)
            _extract_zip(archive, base_path)

        self.names = self._collect_songs()

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate
        self.schema = SampleSchema.STACKED

        if use_silent_dector:
            self.silent_dector = SilentDetector()
        else:
            self.silent_dector is None

        self.max_retries = max_retries
        self._sample_bundle_step = 0

    def _get_track(self, name, source):
        return Path(self._path) / name / f"{source}{_EXT}"

    def _load_sample(self, n: int) -> Tuple[torch.Tensor, int, int, str]:
        name = self.names[n]
        wavs = []
        num_frames = None
        for source in self.sources:
            track = self._get_track(name, source)
            wav = self.load_segment(track)

            if num_frames is None:
                num_frames = wav.shape[-1]
            else:
                if wav.shape[-1] != num_frames:
                    raise ValueError("num_frames do not match across sources")
            wavs.append(wav)

        stacked = torch.stack(wavs)
        return stacked, name

    def _collect_songs(self):
        if self.split == "validation":
            return _VALIDATION_SET
        path = Path(self._path)
        names = []
        for root, folders, _ in os.walk(path, followlinks=True):
            root = Path(root)
            if root.name.startswith(".") or folders or root == path:
                continue
            name = str(root.relative_to(path))
            if self.split and name in _VALIDATION_SET:
                continue
            names.append(name)
        return sorted(names)

    def __getitem__(self, n: int) -> Bundle:
        """Load the n-th sample from the dataset.

        Args:
            n (int): The index of the sample to be loaded
        Returns:
            waveform (Tensor):
                        
            name (str):

        """
        waveform, name = self._load_sample(n)
        metadata = {}
        metadata[MetadataKey.PATH] = name
        metadata[MetadataKey.SAMPLE_RATE] = self.sample_rate
        return Bundle(
            waveform=waveform,
            metadata=metadata,
            schema=self.schema,
        )

    def __len__(self) -> int:
        return len(self.names)

    def _random_choice(self, source: str):
        n = self._random_index()
        name = self.names[n]
        track = self._get_track(name, source)
        segment = self.load_segment(track)
        return segment

    def random_choice(self, source: str):
        return self.safe_random_sample(self._random_choice, source)
# EOF
