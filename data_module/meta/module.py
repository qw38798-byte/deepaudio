import torch
import torch.distributed as dist

from torch import Tensor
from torch.utils.data import DataLoader
import torchaudio
from torchaudio.datasets import MUSDB_HQ
from lightning import pytorch as pl

from deepaudio.utils.transform import AudioTransform
from deepaudio.utils.types import LabelName, KEY

from .preprocessor import Preprocessor
from .indexed import IndexedMetaDataset

from deepaudio.utils.types import DatasetName

from einops import rearrange
from typing import List, Dict, Callable, Tuple
from dataclasses import dataclass, field
from pathlib import Path

META_DIRNAME = "meta"


@dataclass(eq=False)
class MetaDataModule(pl.LightningDataModule):
    batch_size: int = 1
    sample_rate: int = 44100
    duration: float = 3.
    overlap_ratio: float = 0.5
    num_tracks: int = None
    transform: Callable[[Tensor], Tensor] = AudioTransform()
    root: str = "dataset"
    workspace: str = "workspace"
    data_format: Tuple[KEY] = (KEY.AUDIO, KEY.LabelName)
    sample_per_source: bool = True
    datasets: Tuple[DatasetName] = (DatasetName.MUSDB_HQ,)
    sources: Tuple[LabelName] = (LabelName.BASS, LabelName.DRUMS, LabelName.OTHER, LabelName.VOCALS)
    shuffle: bool = True
    num_workers: int = 8
    def __post_init__(self):
        super().__init__()

        self.sources = sorted(self.sources)
        self.root = Path(self.root)
        self.workspace = Path(self.workspace)

        self.preprocessor = Preprocessor(
            root=self.root,
            workspace=self.workspace,
            duration=self.duration,
            overlap_ratio=self.overlap_ratio
        )

    def preprocess(self):
        for dataset in self.datasets:
            csv_path: Path = self.workspace / META_DIRNAME / "indices" / dataset / "train.csv"

            if not csv_path.exists():
                self.preprocessor.process(dataset)

    def prepare_data(self):
        self.preprocess()

    def setup(self, stage = None):
        if stage == "fit":
            self.train_dataset = IndexedMetaDataset(
                root=self.workspace, # Relys on Preprocessor
                duration=self.duration,
                sample_rate=self.sample_rate,
                num_tracks=self.num_tracks,
                data_format=self.data_format,
                sample_per_source=self.sample_per_source,
                datasets=self.datasets,
                sources=self.sources,
                transform=self.transform,
            )

            self.val_dataset = MUSDB_HQ(
                root=self.root,
                subset="test",
                sources=self.sources
            )

        elif stage == "validate":
            self.val_dataset = MUSDB_HQ(
                root=self.root,
                subset="test",
                sources=self.sources
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            num_workers=self.num_workers
        )

    def save_example(self, duration: float = 30.):
        num_batches = duration // (self.batch_size * self.duration)

        batch_list = []
        for i, batch in enumerate(self.train_dataloader()):
            batch_list.append(batch[self.data_format.index(KEY.AUDIO)])
            if i == num_batches:
                break

        x = torch.cat(batch_list) # (batch_size, num_sources, ...)
        x = rearrange(x, "n s c t -> s c (n t)")

        for i, source in enumerate(self.sources):
            torchaudio.save(f"assets/{source}.wav", x[i], sample_rate=self.sample_rate)
# EOF
