from typing import Optional

from torch.utils.data import Dataset

from .abc import BaseDataModule


class FlexibleDataModule(BaseDataModule):
    def __init__(
        self,
        dataset: Optional[Dataset] = None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        **kwargs,
    ):
        super().__init__()

        if dataset is not None:
            self._train_dataset = dataset
            self._val_dataset = dataset

        elif train_dataset is not None:
            self._train_dataset = train_dataset

        elif val_dataset is not None:
            self._val_dataset = val_dataset

    @property
    def train_dataset(self):
        return self._train_dataset

    @property
    def val_dataset(self):
        return self._val_dataset
# EOF