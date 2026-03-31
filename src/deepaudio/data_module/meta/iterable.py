import torch
import torch.nn.functional as F
import torchaudio
import pandas as pd
import h5py
import math
import hashlib

from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info
from typing import List, Dict, Callable, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path

from deepaudio.utils.transform import AudioTransform
from deepaudio.utils.types import KEY, LabelName, DatasetName

SAMPLE = Dict[KEY, Tensor]
META_DIRNAME = "meta"


@dataclass(eq=False)
class IterableMetaDataset(IterableDataset):
    root: str = "workspace"
    duration: float = 3.0
    sample_rate: int = 44100
    num_sources: int = None
    data_format: Tuple[KEY] = (KEY.AUDIO, KEY.LabelName)
    sample_per_source: bool = True
    datasets: Tuple[DatasetName] =(DatasetName.MUSDB_HQ,)
    sources: Tuple[LabelName] = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
    transform: Callable[[Tensor], Tensor] = AudioTransform()
    def __post_init__(
        self,
    ):
        super().__init__()

        self.root = Path(self.root)

        self.return_transform = KEY.TRANSFORM in self.data_format

        if self.return_transform:
            self.transform: AudioTransform
            self.transform_to_id = {
                transform: i for i, transform in  enumerate(self.transform.transform_types)
            }
            self.num_transforms = len(self.transform.transform_types)

        if KEY.LabelName in self.data_format:
            self.label_to_id = {
                source_type: i for i, source_type in enumerate(self.sources)
            }
            self.num_labels = len(self.sources)

        self.sources = sorted(self.sources)

        meta_list = []

        for dataset in self.datasets:
            csv_path = self.root / META_DIRNAME / "indices" / dataset / "train.csv"
            df = pd.read_csv(csv_path)
            meta_list += df.to_dict(orient="records")

        self._meta_list = meta_list

        self.start = 0
        self.end = len(self)

    def __len__(self):
        return len(self._meta_list)

    def _group_metas_by_source(self, meta_list):
        meta_list_per_source = {
            source: [] for source in self.sources
        }
        for meta in meta_list:
            meta_list_per_source[meta[KEY.LabelName]].append(meta)

        return meta_list_per_source

    def __iter__(self):
        if self.sample_per_source:
            meta_list_per_source = self._group_metas_by_source(
                self._meta_list[self.start: self.end]
            )
            indices_per_source = {
                source: torch.randperm(len(meta_list_per_source[source]))
                for source in self.sources
            }
            pointer_per_source = { source: 0 for source in self.sources }
            num_samples = min(len(meta_list_per_source[source]) for source in self.sources)

        else:
            meta_list = self._meta_list[self.start: self.end]
            indices = torch.randperm(meta_list)
            pointer = 0
            num_samples = len(meta_list)

        for i in range(num_samples):
            meta_list = []
            if self.sample_per_source:
                for source in self.sources:
                    pointer = pointer_per_source[source]
                    indice = indices_per_source[source][pointer]
                    meta_list.append(meta_list_per_source[source][indice])
                    pointer_per_source[source] = pointer + 1

            else:
                for _ in range(self.num_sources):
                    indice = indices[pointer]
                    meta_list.append(meta_list[indice])
                    pointer = pointer + 1

            sample_list = [self._load_sample(meta) for meta in meta_list]
            yield self.collect(sample_list)

    def collect(self, sample_list):
        return [
            torch.stack([sample[key] for sample in sample_list], dim=0)
        for key in self.data_format]

    @torch.no_grad()
    def resample(self, x: Tensor, sample_rate: int):
        return torchaudio.transforms.Resample(sample_rate, self.sample_rate)(x)

    def _load_sample(self, meta: Dict):
        uri: str = meta[KEY.URI]
        label = meta[KEY.LabelName]
        offset = meta[KEY.OFFSET]

        if uri.endswith(".wav"):
            sample_rate = torchaudio.info(uri).sample_rate
            num_frames = int(self.duration * sample_rate)
            audio, sample_rate = torchaudio.load(
                uri,
                frame_offset=offset,
                num_frames=num_frames,
            )

        elif uri.endswith(".h5"):
            with h5py.File(uri, "r") as hf:
                sample_rate = hf.attrs[KEY.SAMPLE_RATE]
                num_frames = int(self.duration * sample_rate)
                max_num_frames = hf.attrs[KEY.NUM_FRAMES]
                end = min(offset + num_frames, max_num_frames)
                audio = hf[label][:, offset: end]
                audio = torch.from_numpy(audio)

        else:
            raise ValueError(f"uri: {uri}")

        # Pad
        if audio.size(-1) < num_frames:
            audio = F.pad(audio, (0, num_frames - audio.size(1)))

        # Resample
        if sample_rate != self.sample_rate:
            audio = self.resample(audio, sample_rate)

        # Transform
        with torch.no_grad():
            if self.return_transform:
                audio, transform = self.transform(audio)
            else:
                audio = self.transform(audio)

        sample = dict()

        for key in self.data_format:
            match key:
                case KEY.AUDIO:
                    sample[key] = audio
                case KEY.LabelName:
                    sample[key] = F.one_hot(
                        torch.tensor(self.label_to_id[label]),
                        self.num_labels
                    )
                case KEY.TRANSFORM:
                    sample[key] = F.one_hot(
                        torch.tensor(self.transform_to_id[transform]),
                        self.num_transforms
                    )
        return sample

    @staticmethod
    def worker_init_fn(worker_id):
        worker_info = get_worker_info()
        dataset: IterableMetaDataset = worker_info.dataset
        metas_per_worker = math.ceil(len(dataset._meta_list) / worker_info.num_workers)

        start = worker_id * metas_per_worker
        end = min(start + metas_per_worker, len(dataset))
        dataset.start = start
        dataset.end = end
# EOF
