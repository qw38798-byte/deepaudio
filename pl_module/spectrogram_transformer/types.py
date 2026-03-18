from enum import StrEnum, auto


class INPUT(StrEnum):
    PATCH: str = auto()
    FRAME: str = auto()


class PIPELINE(StrEnum):
    MAE: str = auto()
    AUDIOSET: str = auto()


class HEAD(StrEnum):
    # Pretrain
    REC: str = auto() # reconstruction
    InfoNCE: str = auto()
    #
    AUDIOSET_CLS: str = auto()