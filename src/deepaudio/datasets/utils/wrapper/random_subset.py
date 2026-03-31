import random
from typing import List
from pathlib import Path

from torch.utils.data import Dataset

from deepaudio.protocol.dataset import DatasetName, SubsetName

from ..mixin import SegmentMixin
from ..registry import DatasetRegistry


class RandomSubsetDatasetWrapper(SegmentMixin, Dataset):
    """
    A dataset that randomly selects a subset from a given list of subsets.

    Args:
        name: The name of the dataset.
        subsets: A single subset or a list of subsets to randomly select from.
        num_channels: The number of audio channels.
        sample_rate: The sample rate of the audio.
        duration: The duration of the audio in seconds.
        dataset_kwargs: Additional keyword arguments to pass to the dataset constructor.

    Returns:
        A dataset that randomly selects a subset from the given list of subsets.
    """
    def __init__(
        self,
        name: DatasetName,
        subsets: SubsetName | List[SubsetName],
        steps_per_epoch: int = 100_000,
        *,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 10.,
        **dataset_kwargs,
    ):
        super().__init__()

        self.steps_per_epoch = steps_per_epoch

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration

        cls = DatasetRegistry.get(name)

        if not isinstance(subsets, list):
            subsets = [subsets]

        self.datasets: List[Dataset] = [
            cls(
                subset=subset,
                num_channels=self.num_channels,
                sample_rate=self.sample_rate,
                duration=self.duration,
                **dataset_kwargs
            ) for subset in subsets
        ]
        self.subsets = subsets

    def __getitem__(self, _: int):
        dataset: SegmentMixin = random.choice(self.datasets)
        return dataset.get_random_segment()

    def export(self, save_dir = None, index = None):
        super().export(save_dir, index)
        if save_dir is None:
            save_dir = "assets"
        save_dir = Path(save_dir)

        for subset, dataset in zip(self.subsets, self.datasets):
            try:
                dataset.export(f"{save_dir}/{self.__class__.__name__}/{subset}", index)
            except Exception as e:
                print(f"{e}: Failed to export {dataset}")

    def __len__(self):
        return self.steps_per_epoch