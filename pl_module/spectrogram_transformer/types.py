from enum import StrEnum, auto


class InputType(StrEnum):
    PATCH: str = auto()
    FRAME: str = auto()


class PipelineType(StrEnum):
    MAE: str = auto()
    AUDIOSET: str = auto()


class HeadType(StrEnum):
    # Pretrain
    REC: str = auto() # reconstruction
    InfoNCE: str = auto()
    #
    AUDIOSET_CLS: str = auto()