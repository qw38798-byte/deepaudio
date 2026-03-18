import torch
import math
import matplotlib.pyplot as plt

from torchvision.transforms import v2
from torchvision.datasets import MNIST
from torch import Tensor
from lightning import pytorch as pl
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from matplotlib.axes import Axes
from dataclasses import dataclass
from typing import Callable



@dataclass(eq=False)
class MNISTDM(pl.LightningDataModule):
    r"""
    """
    root: str = "/home/zhuyin/dataset"
    transform: Callable[[Tensor], Tensor] = None
    batch_size: int = 64
    num_workers: int = 32
    pin_memory: bool = True
    shuffle: bool = True
    download: bool = True
    def __post_init__(
        self,
    ):
        super().__init__()

        if self.transform is None:
            self.transform = v2.Compose([
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                # v2.Normalize((0.1307,), (0.3081,))
            ])

    def setup(self, stage):
        self.train_db = MNIST(
            self.root,
            train=True,
            transform=self.transform,
            download=self.download
        )

        self.val_db = MNIST(
            root=self.root,
            train=False,
            transform=self.transform,
            target_transform=None,
            download=self.download
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_db,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_db,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory
        )

    def show(self, nrow: int = None):
        imgs, labels = next(iter(self.train_dataloader()))
        print(f"Sample shape: {imgs[0].shape}. Label: {labels}")
        nrow = int(math.sqrt(self.batch_size))
        ax: Axes = plt.gca()
        ax.set_axis_off()
        x = make_grid(imgs, nrow=nrow)
        ax.imshow(x.permute(1, 2, 0), cmap="gray")
# EOF