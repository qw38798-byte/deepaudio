from abc import ABC, abstractmethod
from typing import Literal, Dict, Any

from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader


class BaseDataModule(LightningDataModule, ABC):
    def __init__(self):
        super().__init__()

        self._dataloader_config: Dict[Literal["train", "val"], Dict[str, Any]] = {}

        for stage in ("train", "val"):
            self._dataloader_config[stage] = {
                "batch_size": 1,
                "num_workers": 8,
            }

    @property
    @abstractmethod
    def train_dataset(self):
        ...

    @property
    def val_dataset(self):
        ...

    @property
    def dataloader_config(self):
        return self._dataloader_config

    def update_train_dataloader_config(self, **kwargs):
        self._dataloader_config["train"] |= kwargs

    def update_val_dataloader_config(self, **kwargs):
        self._dataloader_config["val"] |= kwargs

    def update_dataloader_config(self, **kwargs):
        self.update_train_dataloader_config(**kwargs)
        self.update_val_dataloader_config(**kwargs)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, **self.dataloader_config["train"])

    def val_dataloader(self):
        return DataLoader(self.val_dataset, **self.dataloader_config["val"])
# EOF