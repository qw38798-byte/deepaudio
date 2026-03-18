import bisect
import random
import itertools
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Literal, overload

from torch import Tensor
from torch.utils.data import Dataset

from deepaudio.environ import RAWSTEMS_DATASET_DIR

from ..utils import SegmentMixin, RandomSampleMixin
from ..registry import DatasetRegistry, DATASET
from .types import PRIMARY, SUB as SUBCATEGORY, PRIMARY_TO_SUB, PRIMARY_NO_SUB


class RawStemsTrain(SegmentMixin, RandomSampleMixin, Dataset):
    """
    ```
   dataset_dir/
    ├── rawstems/
    │   └── train/ # 57 GB
    │   |   └── {track_name}/
    │   |       └── {primary_category}/
    │   |           └── {sub_category}/
    │   |               └── waveform_1.flac
    |   |               └── waveform_2.flac
    │   |
        ├── test/ # 30 GB
            └── {primary_category}/
                └── mixture_0.wav
                └── target_1.wav
    ```
    """
    def __init__(
        self,
        dataset_dir: Path = RAWSTEMS_DATASET_DIR,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        self.dataset_dir = Path(dataset_dir) / 'rawstems' / 'train'
        self.track_list: List[Path] = sorted([child.name for child in self.dataset_dir.iterdir()])
        # For access in order
        self.track_sub_files: Dict[str, Dict[SUBCATEGORY, List[Path]]] = {
            track: {}
        for track in self.track_list}
        self.track_count: Dict[str, int] = {}
        self.track_sub_count: Dict[str, Dict[SUBCATEGORY, int]] = {
            track: {}
        for track in self.track_list}
        # For random access
        self.sub_track_files: Dict[SUBCATEGORY, Dict[str, List[Path]]] = {
            sub_category: {}
        for sub_category in SUBCATEGORY
        }
        self.sub_count_dict: Dict[SUBCATEGORY, Dict[str, int]] = {}
        self.init_profile()

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def _update(self, track_name: str, sub_category: SUBCATEGORY, files: List[Path]):
        self.track_sub_files[track_name][sub_category] = files
        self.sub_track_files[sub_category][track_name] = files
        self.track_sub_count[track_name][sub_category] = len(self.track_sub_files[track_name][sub_category])

    def init_profile(self):
        for track_name in self.track_list:
            track_dir = self.dataset_dir / track_name
            for primary_dir in track_dir.iterdir():
                primary = primary_dir.name

                if primary not in PRIMARY:
                    continue

                if primary in PRIMARY_NO_SUB:
                    sub = primary_dir.name
                    assert sub in SUBCATEGORY, f"Unknown sub category: {sub}"
                    files = list(primary_dir.iterdir())
                    self._update(track_name, sub, files)
                else:
                    for sub_dir in primary_dir.iterdir():
                        sub = sub_dir.name
                        if sub in SUBCATEGORY:
                            files = list(sub_dir.iterdir())
                            self._update(track_name, sub, files)

        for track_name in self.track_list:
            self.track_count[track_name] = 0
            for sub in self.track_sub_count[track_name].keys():
                self.track_count[track_name] += self.track_sub_count[track_name][sub]

        self.prefix_counts = list(itertools.accumulate([
            self.track_count[track]
        for track in self.track_list]))

        for sub in SUBCATEGORY:
            self.sub_count_dict[sub] = {
                track_name: len(self.sub_track_files[sub][track_name])
            for track_name in self.sub_track_files[sub].keys()
            }

    def parse_index(self, index: int):
        track_index = bisect.bisect_right(self.prefix_counts, index)
        track = self.track_list[track_index]
        relative_index = index
        if track_index > 0:
            relative_index -= self.prefix_counts[track_index - 1]

        subs = sorted(list(self.track_sub_count[track].keys()))
        sub_prefix_counts = list(itertools.accumulate([
            self.track_sub_count[track][sub] for sub in subs
        ]))
        sub_index = bisect.bisect_right(sub_prefix_counts, relative_index)
        sub = subs[sub_index]

        if sub_index > 0:
            relative_index -= sub_prefix_counts[sub_index - 1]
        return track, sub, relative_index

    def __getitem__(self, index: int) -> Tuple[Tensor, str, SUBCATEGORY]:
        index = index % len(self)
        track, sub, relative_index = self.parse_index(index)
        filepath = self.track_sub_files[track][sub][relative_index]
        waveform = self.load_segment(filepath)
        return waveform, track, sub

    def _random_choice(self, subcategory: SUBCATEGORY):
        track = random.choice(list(self.sub_track_files[subcategory].keys()))
        if len(self.sub_track_files[subcategory][track]) == 0:
            return self._random_choice(subcategory)
        filepath = random.choice(self.sub_track_files[subcategory][track])
        waveform = self.load_segment(filepath)
        return waveform

    def _choice_subcategory(self, subcategory: SUBCATEGORY):
        return self.safe_random_sample(self._random_choice, subcategory)

    def _choice_primary(self, primary: PRIMARY):
        subcategory = random.choice(PRIMARY_TO_SUB[primary])
        return self._choice_subcategory(subcategory)

    @overload
    def random_choice(self, subcategory: SUBCATEGORY): ...

    @overload
    def random_choice(self, primary: PRIMARY): ...

    def random_choice(self, source: PRIMARY | SUBCATEGORY):
        if source in SUBCATEGORY:
            return self._choice_subcategory(source)
        else:
            return self._choice_primary(source)

    def __len__(self):
        return self.prefix_counts[-1]


class RawStemsTest(SegmentMixin, Dataset):
    def __init__(
        self,
        dataset_dir: str = RAWSTEMS_DATASET_DIR,
        primary_list: Tuple[PRIMARY] = (PRIMARY.VOCALS, PRIMARY.BASS, PRIMARY.RHYTHM),
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        super().__init__()

        self.dataset_dir = dataset_dir
        if primary_list is None:
            primary_list = list(PRIMARY)
        self.primary_list = sorted(primary_list)

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

        self.primary_files = { primary: self.load_files(primary) for primary in self.primary_list }
        self.primary_count = [ len(self.primary_files[primary]) // 2 for primary in self.primary_list ]
        self.prefix_counts = list(itertools.accumulate(self.primary_count))

    def load_files(self, primary: PRIMARY):
        dataset_dir = Path(self.dataset_dir) / 'rawstems' / 'test' / primary
        return sorted([child for child in dataset_dir.iterdir()])

    def __len__(self):
        return self.prefix_counts[-1]

    def __getitem__(self, index: int):
        primary_index = bisect.bisect_right(self.prefix_counts, index)
        primary = self.primary_list[primary_index]
        relative_index = index
        if primary_index > 0:
            relative_index -= self.prefix_counts[primary_index - 1]

        mixture_path = self.primary_files[primary][relative_index]
        target_path = self.primary_files[primary][relative_index + self.primary_count[primary_index]]
        mixture = self.load_segment(mixture_path)
        target = self.load_segment(target_path)
        return mixture, target, self.primary_list[primary_index]


@DatasetRegistry.register(DATASET.RAWSTEMS)
class RawStems(SegmentMixin, Dataset):
    def __init__(
        self,
        dataset_dir: str = RAWSTEMS_DATASET_DIR,
        subset: Literal["train", "test"] = "train",
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        kwargs = dict(
            dataset_dir=dataset_dir,
            num_channels=num_channels,
            duration=duration,
            sample_rate=sample_rate
        )
        match subset:
            case "train":
                self._dataset = RawStemsTrain(**kwargs)
            case "test":
                self._dataset = RawStemsTest(**kwargs)

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index: int):
        return self._dataset[index]
# EOF