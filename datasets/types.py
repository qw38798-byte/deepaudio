from enum import StrEnum, auto


class DatasetName(StrEnum):
    MUSDB_HQ: str = auto()
    RAWSTEMS: str = auto()
    BTPAB: str = auto()
    URBAN: str = auto()
    DAPS: str = auto()
    DNS4: str = auto()
    COMMON_VOICE: str = auto()
    VCTK: str = auto()
    JAMENDO: str = auto()
    AUDIOSET: str = auto()
    DAC: str = auto()


class SubsetName(StrEnum):
    TRAIN: str = auto()
    VALID: str = auto()
    TEST: str = auto()
