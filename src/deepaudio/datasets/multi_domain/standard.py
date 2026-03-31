import random
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset

from deepaudio.protocol.augment import AudioAugment
from deepaudio.protocol.dataset import AudioDataset, DatasetName, SubsetName

from ..utils import DatasetRegistry, SegmentMixin, RandomSubsetDatasetWrapper


_EXT = "mp3"


class MultiDomain(SegmentMixin, Dataset):
    """
    A multi-domain audio dataset that randomly samples from multiple specified audio datasets.

    This dataset acts as a wrapper that aggregates several individual audio datasets
    (e.g., speech, music, environmental sounds). During each iteration, it randomly
    selects one of the configured datasets and returns a random audio segment from it.

    Unlike :py:class:`BalancedMultiDomainAudio` which ensures balanced sampling across
    domains, this class performs **simple random selection** without domain balancing.

    **Key Features:**
    - Supports both direct dataset instances and dataset subsets via `RandomSubsetDataset`
    - Optional on-the-fly audio augmentation
    - Configurable virtual epoch length via `steps_per_epoch`
    - Export functionality for debugging and visualization

    **Default Supported Datasets:**
    
    **Speech Domain:**
    - DAPS: sample rate 44kHz, 21 GB
    - Common_Voice: sample rate 32kHz, 87.74 GB
        - Train, Test, Valid subsets
    - VCTK: sample rate 8kHz, 11 GB

    **Music Domain:**
    - Jamendo: sample rate 44kHz, 681 GB
    - MUSDB_HQ: sample rate 44kHz
        - Train: 19 GB, Test: 11 GB
    - RawStems: sample rate 44kHz
        - Train: 57 GB, Test: 30 GB

    **Environmental Sounds:**
    - AudioSet: sample rate 44kHz, 45 GB
        - Train, Valid subsets

    **Parameters:**
    ----------
    datasets : Dict[DatasetName, List[SubsetName]], optional
        Dictionary mapping dataset identifiers to their subsets.
        If None, uses the default `_ALL_SUPPORTED_DATASETS` configuration.
        
    num_channels : int, default=2
        Number of audio channels (1 for mono, 2 for stereo).
        
    sample_rate : int, default=44100
        Target sample rate in Hz. Audio will be resampled if necessary.
        
    duration : float, default=10.0
        Duration of audio segments in seconds.
        
    augment : AudioAugment, optional
        Audio augmentation pipeline, see: :py:class:`AudioAugment`.from_preset(task="codec").
        
    steps_per_epoch : int, default=100_000
        Virtual length of the dataset. Defines how many iterations make one epoch.

    **Examples:**
    ----------
    Basic usage with default datasets:
    ```python
    dataset = MultiDomain()
    audio_segment = dataset[0]  # Random segment from any default dataset
    ```

    Custom dataset configuration:
    ```python
    custom_config = {
        DatasetName.COMMON_VOICE: [SubsetName.TRAIN, SubsetName.VALID],
        DatasetName.MUSDB_HQ: [SubsetName.TRAIN],
        DatasetName.AUDIOSET: [SubsetName.TRAIN]
    }
    dataset = MultiDomain(datasets=custom_config, duration=6.0)
    ```

    With augmentation enabled:
    ```python
    from deepaudio.module.audio import AudioAugment, TaskType
    
    augmenter = AudioAugment.from_preset(sample_rate=44100, task=TaskType.CodecType)
    dataset = MultiDomain(augment=augmenter, enable_augment=True)
    ```

    **Methods:**
    ----------
    __getitem__(index)
        Returns a random audio segment from a randomly selected dataset.
        Note: The `index` parameter is ignored for random sampling.
        
    __len__()
        Returns `steps_per_epoch`, defining the virtual dataset size.
    
    enable_augment()
        Enables audio augmentation to returned segments.
        
    disable_augment()
        Disables audio augmentation to returned segments.
        
    export(save_dir=None, index=None)
        Exports sample segments from all configured datasets for debugging.
    """
    _ALL_SUPPORTED_DATASETS = {
        DatasetName.DAPS: None,
        DatasetName.COMMON_VOICE: [SubsetName.TRAIN, SubsetName.TEST, SubsetName.VALID],
        DatasetName.VCTK: None,
        DatasetName.JAMENDO: None,
        DatasetName.MUSDB_HQ: [SubsetName.TRAIN, SubsetName.TEST],
        DatasetName.RAWSTEMS: [SubsetName.TRAIN, SubsetName.TEST],
        DatasetName.AUDIOSET: [SubsetName.TRAIN, SubsetName.VALID],
    }

    def __init__(
        self,
        datasets: Dict[DatasetName, List[SubsetName]] = None,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        augment: AudioAugment = None,
        enable_grad: bool = False,
        steps_per_epoch: int = 100_000
    ):
        super().__init__()

        if datasets is None:
            datasets = self._ALL_SUPPORTED_DATASETS

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration
        self.inference_mode = not enable_grad
        self.steps_per_epoch = steps_per_epoch

        self.augment = augment
        self._enable_augment = augment is not None

        self.datasets: Dict[DatasetName, AudioDataset] = {}

        for name, subsets in datasets.items():
            cls = DatasetRegistry.get(name)
            if subsets is None:
                self.datasets[name] = cls(
                    num_channels=self.num_channels,
                    sample_rate=self.sample_rate,
                    duration=self.duration,
                )
            else:
                self.datasets[name] = RandomSubsetDatasetWrapper(
                    name=name,
                    subsets=subsets,
                    num_channels=self.num_channels,
                    sample_rate=self.sample_rate,
                    duration=self.duration
                )

        self.dataset_names = list(self.datasets.keys())

    def __len__(self):
        return self.steps_per_epoch

    def enable_augment(self):
        self._enable_augment = True
        return self

    def disable_augment(self):
        self._enable_augment = False
        return self

    def __getitem__(self, _: int):
        with torch.inference_mode(self.inference_mode):
            name = random.choice(self.dataset_names)
            dataset = self.datasets[name]
            segment = dataset.get_random_segment()
            if self._enable_augment:
                segment = self.augment(segment)
            return segment

    def export(self, save_dir: Path = None, index: int = None):
        super().export(save_dir, index)

        if save_dir is None:
            save_dir = f"assets"

        cur_save_dir = Path(save_dir) / self.__class__.__name__
        cur_save_dir.mkdir(parents=True, exist_ok=True)

        for name, dataset in self.datasets.items():
            try:
                dataset.export(cur_save_dir, index)
            except Exception as e:
                print(f"{e}: Failed to export {name}")
                self.save_segment(
                    dataset.get_random_segment(),
                    cur_save_dir/f"{dataset.__class__.__name__}.{_EXT}"
                )
# EOF