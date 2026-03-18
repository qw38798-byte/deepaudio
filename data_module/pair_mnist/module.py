import torch
import math
import matplotlib.pyplot as plt

from torch import Tensor
from lightning import pytorch as pl
from torch.utils.data import DataLoader
from .dataset import MNIST, BatchSampler
from .utils import mnist_transform
from torchvision.utils import make_grid
from matplotlib.axes import Axes
from dataclasses import dataclass
from typing import Tuple, Callable


@dataclass(eq=False)
class MNISTDM(pl.LightningDataModule):
    r"""
    """
    num_classes: int
    homogeneous: bool = False
    batch_size: int = 32
    root: str = "/home/zhuyin/dataset"
    transform: Callable[[Tensor], Tensor] = mnist_transform
    allowed_labels: Tuple[int] = range(10)
    excluded_labels: Tuple[int] = ()
    num_workers: int = 4
    pin_memory: bool = True
    shuffle: bool = False
    def __post_init__(
        self,
    ):
        super().__init__()
        self.num_workers = self.num_workers * torch.cuda.device_count()

    def setup(self, stage):
        self.train_db = MNIST(
            root=self.root,
            train=True,
            transform=self.transform,
            target_transform=None,
            download=False
        )

        self.train_sampler = BatchSampler(
            self.train_db,
            homogeneous=self.homogeneous,
            num_classes=self.num_classes,
            batch_size=self.batch_size,
            allowed_labels=self.allowed_labels,
            excluded_labels=self.excluded_labels,
        )

        self.val_db = MNIST(
            root=self.root,
            train=False,
            transform=self.transform,
            target_transform=None,
            download=False
        )

        self.val_sampler = BatchSampler(
            self.val_db,
            homogeneous=self.homogeneous,
            num_classes=self.num_classes,
            batch_size=self.batch_size,
            allowed_labels=self.allowed_labels,
            excluded_labels=self.excluded_labels,
        )
        return super().setup(stage)

    def train_dataloader(self):
        return DataLoader(
            self.train_db,
            batch_sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_db,
            batch_sampler=self.val_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

    def show(self, nrow: int = None):
        imgs, labels = next(iter(self.train_dataloader()))
        print(f"image shape: {imgs[0].shape}, label shape: {labels[0].shape}")
        # print(labels)
        if nrow is None:
            nrow = int(math.sqrt(self.batch_size))

        _, axes = plt.subplots(1, self.num_classes)
        if self.num_classes == 1:
            axes = [axes]

        for img, ax in zip(imgs, axes):
            ax: Axes
            ax.set_axis_off()
            x = make_grid(img, nrow=nrow)
            ax.imshow(x.permute(1, 2, 0), cmap="gray")
# EOF