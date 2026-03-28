from enum import StrEnum, auto

from deepaudio.datasets.rawstems.types import PrimaryStem, SubStem, PRIMARY_TO_SUB


class DatasetName(StrEnum):
    RAWSTEMS: str = auto()
    MUSDBHQ: str = auto()


PRIMARY_TO_DATASETS = {
    PrimaryStem.VOCALS: [DatasetName.RAWSTEMS, DatasetName.MUSDBHQ],
    PrimaryStem.RHYTHM: [DatasetName.RAWSTEMS, DatasetName.MUSDBHQ],
    PrimaryStem.GUITAR: [DatasetName.RAWSTEMS],
    PrimaryStem.KEYBOARDS: [DatasetName.RAWSTEMS],
    PrimaryStem.ORCHESTRA: [DatasetName.RAWSTEMS],
    PrimaryStem.SYNTHESIZERS: [DatasetName.RAWSTEMS],
    PrimaryStem.BASS: [DatasetName.RAWSTEMS, DatasetName.MUSDBHQ],
    PrimaryStem.MISC: [DatasetName.RAWSTEMS],
    PrimaryStem.MISC_ROOM: [DatasetName.RAWSTEMS],
}
# EOF