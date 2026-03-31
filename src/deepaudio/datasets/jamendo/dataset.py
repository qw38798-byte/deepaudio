import builtins
import bisect
import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

from torch.utils.data import Dataset

from deepaudio.environ import JAMENDO_DATASET_DIR
from deepaudio.protocol.dataset import AudioDataset, MetadataKey, SampleSchema, Bundle

from ..utils import SegmentMixin
from ..utils.registry import DatasetName, DatasetRegistry


def list_subset_files(subset: Path):
    return sorted([file for file in subset.glob("*.mp3") if not file.name.startswith("._")])


@DatasetRegistry.register(DatasetName.JAMENDO)
class Jamendo(SegmentMixin, Dataset, AudioDataset):
    """
    MTG-Jamendo Dataset, a new open dataset for music auto-tagging.
    It is built using music available at Jamendo under Creative Commons licenses and tags provided by content uploaders.
    The dataset contains over 55,000 full audio tracks with 195 tags from genre, instrument, and mood/theme categories.

    >>> dataset[0]
    (tensor([[ 7.9328e-05, -7.7607e-05,  5.8195e-06,  ...,  1.8913e-04,
          -1.8411e-04,  1.9014e-04],
         [-3.9007e-05,  5.4263e-05, -1.6725e-05,  ...,  1.3616e-04,
           4.1159e-05, -1.8107e-04]]),
    '01',
    '1007901.mp3')
    """
    schema = SampleSchema.MIXTURE
    _TAG_PREFIX_TO_META = {
        "genre": MetadataKey.GENRE,
        "mood/theme": MetadataKey.MOOD,
        "instrument": MetadataKey.INSTRUMENT,
    }

    def __init__(
        self,
        dataset_dir: Path = JAMENDO_DATASET_DIR,
        num_channels: int = 2,
        duration: Optional[float] = None,
        sample_rate: int = 44100,
    ):
        super().__init__()

        self.dataset_dir = Path(dataset_dir) / "jamendo"
        self.metadata_path = Path(__file__).with_name("raw_30s.tsv")
        self.num_subsets = 67
        self.subsets = [f"{i:02d}" for i in range(67)]  # 0-66
        self.files = {
            subset: list_subset_files(self.dataset_dir / subset)
            for subset in self.subsets
        }
        self.counts = [len(self.files[subset]) for subset in self.subsets]
        self.prefix_counts = list(itertools.accumulate(self.counts))
        self.path_to_index: dict[Path, int] = {}

        self.num_channels = num_channels
        self.duration = duration
        self.sample_rate = sample_rate
        self.schema = SampleSchema.MIXTURE
        self.track_metadata: dict[str, dict[MetadataKey, object]] = {}
        self.tag_to_tracks: dict[MetadataKey, dict[str, list[Path]]] = {
            MetadataKey.GENRE: defaultdict(list),
            MetadataKey.MOOD: defaultdict(list),
            MetadataKey.INSTRUMENT: defaultdict(list),
        }
        self._build_path_to_index()
        self._load_track_metadata()

    def __len__(self):
        return sum(self.counts)

    def __getitem__(self, index: int | slice):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return (self[i] for i in range(start, stop, step))

        file_path = self._file_path_from_index(index)
        waveform = self.load_segment(file_path)
        metadata = dict(self.track_metadata.get(file_path.name, {}))
        metadata[MetadataKey.PATH] = file_path
        metadata[MetadataKey.SAMPLE_RATE] = self.sample_rate
        return Bundle(
            waveform=waveform,
            metadata=metadata,
            schema=self.schema,
        )

    def random_track_by_meta(
        self,
        key: MetadataKey,
        value: str,
        rng: random.Random | None = None,
    ) -> Bundle:
        if key not in self.tag_to_tracks:
            raise ValueError(f"{key} is not a searchable Jamendo tag key.")

        tracks = self.tag_to_tracks[key].get(value, [])
        if not tracks:
            raise ValueError(f"No Jamendo tracks found for {key}={value!r}.")

        chooser = rng.choice if rng is not None else random.choice
        file_path = chooser(tracks)
        return self[self._index_from_file_path(file_path)]

    def random_track_by_genre(
        self,
        genre: str,
        rng: random.Random | None = None,
    ) -> Bundle:
        return self.random_track_by_meta(MetadataKey.GENRE, genre, rng=rng)

    def random_track_by_mood(
        self,
        mood: str,
        rng: random.Random | None = None,
    ) -> Bundle:
        return self.random_track_by_meta(MetadataKey.MOOD, mood, rng=rng)

    def random_track_by_instrument(
        self,
        instrument: str,
        rng: random.Random | None = None,
    ) -> Bundle:
        return self.random_track_by_meta(MetadataKey.INSTRUMENT, instrument, rng=rng)

    def available_meta_values(self, key: MetadataKey) -> list[str]:
        if key not in self.tag_to_tracks:
            raise ValueError(f"{key} is not a searchable Jamendo tag key.")
        return sorted(self.tag_to_tracks[key].keys())

    def _file_path_from_index(self, index: int) -> Path:
        subset_index = bisect.bisect_right(self.prefix_counts, index)
        file_index = index
        if subset_index > 0:
            file_index = index - self.prefix_counts[subset_index - 1]
        return self.files[self.subsets[subset_index]][file_index]

    def _index_from_file_path(self, file_path: Path) -> int:
        try:
            return self.path_to_index[file_path]
        except KeyError as exc:
            raise ValueError(f"Unexpected Jamendo path: {file_path}") from exc

    def _build_path_to_index(self) -> None:
        running_index = 0
        for subset in self.subsets:
            for file_path in self.files[subset]:
                self.path_to_index[file_path] = running_index
                running_index += 1

    def _load_track_metadata(self) -> None:
        if not self.metadata_path.exists():
            return

        with self.metadata_path.open() as file_obj:
            next(file_obj, None)
            for line in file_obj:
                line = line.rstrip("\n")
                if not line:
                    continue

                parts = line.split("\t")
                if len(parts) < 6:
                    continue

                path_value = parts[3]
                tags_value = parts[5]
                file_name = Path(path_value).name
                metadata = self._parse_tags(tags_value)
                self.track_metadata[file_name] = metadata

                track_path = self.dataset_dir / path_value
                if not track_path.exists():
                    subset_name = Path(path_value).parent.name.zfill(2)
                    track_path = self.dataset_dir / subset_name / file_name

                if not track_path.exists():
                    continue

                for key in (MetadataKey.GENRE, MetadataKey.MOOD, MetadataKey.INSTRUMENT):
                    for value in metadata.get(key, []):
                        self.tag_to_tracks[key][value].append(track_path)

    def _parse_tags(self, tags_value: str) -> dict[MetadataKey, object]:
        metadata: dict[MetadataKey, object] = {}
        grouped_tags: dict[MetadataKey, list[str]] = defaultdict(list)

        for raw_tag in builtins.filter(None, tags_value.split(",")):
            if "---" not in raw_tag:
                continue
            prefix, value = raw_tag.split("---", 1)
            meta_key = self._TAG_PREFIX_TO_META.get(prefix)
            if meta_key is None:
                continue
            grouped_tags[meta_key].append(value)

        for key, values in grouped_tags.items():
            metadata[key] = sorted(set(values))
        return metadata
# EOF
