from lightning.pytorch import LightningDataModule
from deepaudio.datasets.lmdb import LMDBSource, LMDBMixture


class LMDB(LightningDataModule):
    def __init__(
        self,

    ):
        super().__init__()

    def setup(self, stage):
        dataset = LMDBMixture(

        )
# EOF