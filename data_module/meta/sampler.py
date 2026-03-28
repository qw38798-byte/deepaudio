import pandas as pd

import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

from dataclasses import dataclass, field
from typing import List, Tuple
from pathlib import Path
from deepaudio.utils.types import DatasetName, LabelName, KEY

META_DIRNAME = "meta"

@dataclass(eq=False)
class BatchSampler:
    batch_size: int = 1
    workspace: str = "workspace"
    num_sources: int = None
    sample_per_source: bool = True
    sources: Tuple[LabelName] = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
    datasets: Tuple[DatasetName] =(DatasetName.MUSDB_HQ,)
    num_replicas: int = None
    rank: int = None
    def __post_init__(self):
        assert not (self.sample_per_source and self.num_sources is not None)
        if self.num_sources is None:
            self.num_sources = len(self.sources)
        self.sources = sorted(self.sources)
        self.workspace = Path(self.workspace)
        self._meta_list = self.load_meta_list()

        if self.sample_per_source:
            self._meta_list_per_source = {
                source: [] for source in self.sources
            }

            for meta in self._meta_list:
                self._meta_list_per_source[meta[KEY.LabelName]].append(meta)

            self.num_samples_per_source = {
                source: len(self._meta_list_per_source[source])
                for source in self.sources
            }

            self.num_samples = min(self.num_samples_per_source.values())

        else:
            self.num_samples = len(self._meta_list) // self.num_sources

    def set_epoch(self, epoch):
        self.epoch = epoch

    def load_meta_list(self):
        meta_list = []

        for dataset in self.datasets:
            csv_path = self.workspace / META_DIRNAME / "indices" / dataset / "train.csv"
            df = pd.read_csv(csv_path)
            meta_list += df.to_dict(orient="records")
        return meta_list

    def __len__(self):
        return self.num_samples // self.batch_size

    def __iter__(self):
        g = torch.Generator()

        g.manual_seed(self.epoch)

        # Global
        # Shuffled_indices
        # Pointer

        if self.sample_per_source:
            local_indices_per_source = {
                source: torch.randperm(len(self._meta_list_per_source[source]), generator=g)
                for source in sorted(self.sources)
            }

            if self.rank is not None:
                pointer_per_source = {
                    source: self.rank for source in sorted(self.sources)
                }
            else:
                pointer_per_source = {
                    source: 0 for source in sorted(self.sources)
                }
        else:
            local_indices = torch.randperm(len(self._meta_list), generator=g)

            if self.rank is not None:
                pointer = self.rank
            else:
                pointer = 0

        if self.rank is not None:
            stride = self.num_replicas
        else:
            stride = 1

        for _ in range(len(self)):
            batch_list = []

            if self.sample_per_source:
                for _ in range(self.batch_size):
                    meta_list = []
                    for source in self.sources:
                        pointer = pointer_per_source[source]
                        local_indice = local_indices_per_source[source][pointer]
                        meta_list.append(self._meta_list_per_source[source][local_indice])
                        pointer_per_source[source] = (pointer + stride) % self.num_samples_per_source[source]
                    batch_list.append(meta_list)
            else:
                for _ in range(self.batch_size):
                    for _ in range(self.num_samples):
                        local_indice = local_indices[pointer]
                        meta_list = self._meta_list[local_indice]
                        pointer = (pointer + stride) % self.num_samples
                        batch_list.append(meta_list)
                    batch_list.append(meta_list)

            yield batch_list
# EOF
