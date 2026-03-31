import random
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import Dataset

from ..utils import DatasetRegistry, SegmentMixin, RandomSubsetDatasetWrapper

from deepaudio.protocol.augment import AudioAugment
from deepaudio.protocol.dataset import AudioDataset, DatasetName, SubsetName


SPEECH = "speech"
MUSIC = "music"
ENV = "environmental"

_EXT = "mp3"


class BalancedMultiDomain(SegmentMixin, Dataset):
    """
    A multi-domain audio dataset that guarantees balanced sampling across domains in each iteration.

    Unlike :py:class:`MultiDomain` which randomly samples from a single dataset per iteration,
    this class **ensures each batch contains samples from all configured domains**.
    It achieves domain balance by iterating through all domains in each `__getitem__` call,
    selecting a random dataset within each domain, and stacking the audio segments.

    **Key Characteristics:**
    - Domain-Balanced Batches: Each call returns a tensor stacked from all domains.
    - Two-Level Randomization: Randomly selects a dataset within each domain.
    - Flattened Output: The returned tensor has shape `(num_domains, num_channels, sample_length)`.
    - Optional Augmentation: Augmentation can be dynamically enabled/disabled via instance methods.

    **Default Domain-Dataset Mapping:**

    - Speech:
        - DAPS (full dataset)
        - Common_Voice (Train, Test, Valid subsets)
        - VCTK (full dataset)
    - Music:
        - Jamendo (full dataset)
        - MUSDB_HQ (Train, Test subsets)
        - RawStems (Train, Test subsets)
    - Environmental:
        - AudioSet (Train, Valid subsets)

    **Parameters:**
    ----------
    domain_datasets : Dict[str, Dict[DatasetName, List[SubsetName]]], optional
        A nested dictionary defining the sampling structure.
        - Outer key: Domain name (e.g., "speech", "music").
        - Inner key: Dataset identifier.
        - Inner value: List of subsets to sample from, or `None` for the full dataset.
        If `None`, the default `_ALL_SUPPORTED_DATASETS` mapping is used.

    num_channels : int, default=2
        Number of audio channels for the output segments.

    sample_rate : int, default=44100
        Target sample rate in Hz.

    duration : float, default=10.0
        Duration of each audio segment in seconds.

    augment : AudioAugment, optional
        An audio augmentation pipeline, see :py:class:`AudioAugment`.from_preset(task="codec").

    steps_per_epoch : int, default=100_000
        The virtual length of the dataset, defining iterations per epoch.

    **Augmentation Control Methods:**
    ----------
    enable_augment() -> self
        Enables the audio augmentation pipeline. Returns `self` for method chaining.

    disable_augment() -> self
        Disables the audio augmentation pipeline. Returns `self` for method chaining.

    **Returns:**
    ----------
    torch.Tensor
        A concatenated audio tensor with shape `(num_domains, num_channels, sample_length)`.
        For example, with 3 domains and stereo audio, the shape would be `(3, 2, sample_length)`.

    **Examples:**
    ----------
    Basic usage with default domains:
    ```python
    dataset = BalancedMultiDomain(duration=6.0)
    batch = dataset[0]
    ```

    Custom domain configuration:
    ```python
    my_config = {
        "speech": {DatasetName.COMMON_VOICE: [SubsetName.TRAIN]},
        "music": {DatasetName.JAMENDO: None, DatasetName.MUSDB_HQ: [SubsetName.TRAIN]}
    }
    dataset = BalancedMultiDomain(domain_datasets=my_config)
    ```

    Controlling augmentation dynamically:
    ```python
    from deepaudio.module.audio import AudioAugment, TaskType

    augmenter = AudioAugment.from_preset(sample_rate=44100, task=TaskType.CodecType)
    dataset = BalancedMultiDomain(augment=augmenter) 
    
    # Enable augmentation when needed
    dataset.enable_augment()
    batch_with_aug = dataset[0]
    
    # Disable for export or evaluation
    dataset.disable_augment()
    dataset.export("samples/")
    ```
    """
    _ALL_SUPPORTED_DATASETS = {
        SPEECH: {
            DatasetName.DAPS: None,
            DatasetName.COMMON_VOICE: [SubsetName.TRAIN, SubsetName.TEST, SubsetName.VALID],
            DatasetName.VCTK: None,
        },
        MUSIC: {
            DatasetName.JAMENDO: None,
            DatasetName.MUSDB_HQ: [SubsetName.TRAIN, SubsetName.TEST],
            DatasetName.RAWSTEMS: [SubsetName.TRAIN, SubsetName.TEST],
        },
        ENV: {
            DatasetName.AUDIOSET: [SubsetName.TRAIN, SubsetName.VALID],
        }
    }
    def __init__(
        self,
        domain_datasets: Dict[str, Dict[DatasetName, List[SubsetName]]] = None,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        augment: AudioAugment = None,
        enable_grad: bool = False,
        steps_per_epoch: int = 50_000
    ):
        super().__init__()

        if domain_datasets is None:
            domain_datasets = self._ALL_SUPPORTED_DATASETS

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration
        self.steps_per_epoch = steps_per_epoch

        self.augment = augment
        self._enable_augment = self.augment is not None
        self.inference_mode = not enable_grad

        self.domains = list(domain_datasets.keys())

        self.datasets: Dict[str, List[AudioDataset]] = {
            domain: [] for domain in self.domains
        }

        for domain in self.domains:
            datasets = domain_datasets[domain]
            for name, subsets in datasets.items():
                cls = DatasetRegistry.get(name)
                if subsets is None:
                    self.datasets[domain].append(
                        cls(
                            num_channels=self.num_channels,
                            sample_rate=self.sample_rate,
                            duration=self.duration,
                        ),
                    )
                else:
                    self.datasets[domain].append(
                        RandomSubsetDatasetWrapper(
                            name=name,
                            subsets=subsets,
                            num_channels=self.num_channels,
                            sample_rate=self.sample_rate,
                            duration=self.duration
                        )
                    )

    def __len__(self):
        return self.steps_per_epoch

    def enable_augment(self):
        self._enable_augment = True
        return self

    def disable_augment(self):
        self._enable_augment = False
        return self

    def __getitem__(self, _: int):
        items = []
        with torch.inference_mode(self.inference_mode):
            for _, dataset_list in self.datasets.items():
                dataset = random.choice(dataset_list)
                segment = dataset.get_random_segment()
                if self._enable_augment:
                    segment = self.augment(segment)
                items.append(segment)
            return torch.stack(items)

    def export(self, save_dir: Path = None, index: int = None):
        super().export(save_dir, index)

        if save_dir is None:
            save_dir = f"assets"
        save_dir = Path(save_dir) / self.__class__.__name__

        for domain, datasets in self.datasets.items():
            cur_save_dir = (save_dir / domain)
            cur_save_dir.mkdir(parents=True, exist_ok=True)

            for dataset in datasets:
                try:
                    dataset.export(cur_save_dir, index)
                except Exception as e:
                    print(f"{e}: Failed to export {dataset}")
                    self.save_segment(
                        dataset.get_random_segment(),
                        cur_save_dir/f"{dataset.__class__.__name__}.{_EXT}"
                    )
# EOF