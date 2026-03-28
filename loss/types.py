from enum import StrEnum, auto


class CriterionType(StrEnum):
    L1: str = auto()
    L2: str = auto()
    LOG_MAG: str = auto()
    COMPLEX: str = auto()
    SDR: str = auto()


class LossType(StrEnum):
    MEL: str = auto()
    STFT: str = auto()
    SDR: str = auto()
    MULTI_MEL: str = auto()
    MULTI_STFT: str = auto()
