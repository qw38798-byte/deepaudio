import bisect
import itertools
from pathlib import Path
from typing import Optional

from torch.utils.data import Dataset

from deepaudio.environ import JAMENDO_DATASET_DIR

from ..utils import SegmentMixin
from ..registry import DATASET, DatasetRegistry


def filter(subset: Path):
    return sorted([file for file in subset.glob("*.mp3") if not file.name.startswith("._")])


@DatasetRegistry.register(DATASET.JAMENDO)
class JAMENDO(SegmentMixin, Dataset):
    """
    MTG-Jamendo Dataset, a new open dataset for music auto-tagging.
    It is built using music available at Jamendo under Creative Commons licenses and tags provided by content uploaders.
    The dataset contains over 55,000 full audio tracks with 195 tags from genre, instrument, and mood/theme categories.

    >>> dataset[0]
    (tensor([[ 7.9328e-05, -7.7607e-05,  5.8195e-06,  ...,  1.8913e-04,
          -1.8411e-04,  1.9014e-04],
         [-3.9007e-05,  5.4263e-05, -1.6725e-05,  ...,  1.3616e-04,
           4.1159e-05, -1.8107e-04]]),
    44100,
    '01',
    '1007901.mp3')
    """
    def __init__(
        self,
        dataset_dir: Path = JAMENDO_DATASET_DIR,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "jamendo"
        self.num_subsets = 67
        self.subsets = [f"{i:02d}" for i in range(67)] # 0-66
        self.files = {
            subset: filter(self.dataset_dir / subset)
        for subset in self.subsets}
        self.counts = [ len(self.files[subset]) for subset in self.subsets ]
        self.prefix_counts = list(itertools.accumulate(self.counts))

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def __len__(self):
        return sum(self.counts)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))
        subset_index = bisect.bisect_right(self.prefix_counts, index)

        file_index = index
        if subset_index > 0:
            file_index = index - self.prefix_counts[subset_index - 1]

        file_path = self.files[self.subsets[subset_index]][file_index]
        return self.load_segment(file_path), self.subsets[subset_index], self.files[self.subsets[subset_index]][file_index].name
# EOF