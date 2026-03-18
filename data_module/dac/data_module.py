from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader

from deepaudio.datasets.dac import Train, Test
from deepaudio.module.audio import AudioAugment


class DACDataModule(LightningDataModule):
    def __init__(
        self,
        num_channels: int = 2,
        sample_rate: int = 44100,
        duration: float = 2.,
        augment: AudioAugment = None,
        steps_per_epoch: int = 50_000,
    ):
        super().__init__()

        self.train_config = {
            "batch_size": 1,
            "num_workers": 8,
        }

        self.val_config = {
            "batch_size": 1,
            "num_workers": 8,
        }

        self.num_channels = num_channels
        self.sample_rate = sample_rate
        self.duration = duration
        self.augment = augment
        self.steps_per_epoch = steps_per_epoch
        self._is_setup = False

    def setup(self, stage):
        if self._is_setup:
            return

        self.train_dataset = Train(
            num_channels=self.num_channels,
            sample_rate=self.sample_rate,
            duration=self.duration,
            augment=self.augment,
            steps_per_epoch=self.steps_per_epoch,
        )
        # self.test_dataset = Test()
        self._is_setup = True

    def set_train_config(self, **kwargs):
        self.train_config |= kwargs

    def set_val_config(self, **kwargs):
        self.val_config |= kwargs

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            collate_fn=self.train_dataset.collate_fn,
            **self.train_config
        )

    # def val_dataloader(self):
    #     return DataLoader(
    #         self.test_dataset,
    #         collate_fn=self.test_dataset.collate_fn,
    #         **self.val_config
    #     )
# EOF