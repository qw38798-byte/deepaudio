import bisect
import itertools
from pathlib import Path
from typing import Tuple, Optional

from torch import Tensor
from torch.utils.data import Dataset

from deepaudio.environ import DAPS_DATASET_DIR
from deepaudio.protocol.dataset import DatasetName

from ..utils import SegmentMixin, DatasetRegistry


SUBSETS = [
    "clean",
    "ipad_confroom1",
    "ipad_office1",
    "cleanraw",
    "ipad_confroom2",
    "ipad_office2",
    "produced",
    "ipadflat_confroom1",
    "iphone_balcony1",
    "ipad_balcony1",
    "ipadflat_office1",
    "iphone_bedroom1",
    "ipad_bedroom1",
    "ipad_livingroom1",
    "iphone_livingroom1",
    # "sample"
]


def filter(subset: Path):
    return sorted([file for file in subset.glob("*.wav") if not file.name.startswith("._")])


@DatasetRegistry.register(DatasetName.DAPS)
class DAPS(SegmentMixin, Dataset):
    """
    The DAPS (Device and Produced Speech) dataset is a comprehensive collection designed
    to facilitate research in transforming real-world speech recordings into professional-quality audio.

    >>> dataset[0]
    (tensor([[-0.0002, -0.0003, -0.0002,  ..., -0.0008, -0.0009, -0.0007]]),
    44100,
    'clean',
    'f10_script1_clean.wav')
    """
    def __init__(
        self,
        dataset_dir: Path = DAPS_DATASET_DIR,
        subsets: str = SUBSETS,
        num_channels: int = 1,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "daps"
        self.subsets = sorted(subsets)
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

    def __getitem__(self, index: int | slice) -> Tuple[Tensor, int, str, str]:
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))
        subset_index = bisect.bisect_right(self.prefix_counts, index)

        file_index = index
        if subset_index > 0:
            file_index = index - self.prefix_counts[subset_index - 1]

        file_path = self.files[self.subsets[subset_index]][file_index]
        return self.load_segment(file_path), self.subsets[subset_index], self.files[self.subsets[subset_index]][file_index].stem
# EOF