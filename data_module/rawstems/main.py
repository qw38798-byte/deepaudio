from ..utils import _DataModule
from ...datasets.rawstems import RawStemsTest, _TestBase
from ...augment.types import PRESET
from dataclasses import dataclass


@dataclass(eq=False)
class RawStems(_TestBase, _DataModule):
    task: PRESET = PRESET.MSR

    def setup(self, stage):
        # TODO: Add support for RawStemsTrain
        self.train_dataset = RawStemsTest(**{
            f: getattr(self, f) for f in RawStemsTest.__dataclass_fields__
        })
# EOF
