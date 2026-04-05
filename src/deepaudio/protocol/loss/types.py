from enum import StrEnum, auto


class SingleLossType(StrEnum):
    L1: str = auto()
    L2: str = auto()
    LOG_MAG: str = auto()
    COMPRESSED_SP: str = auto()
    SDR: str = auto()
    RMSE: str = auto()


class MultipleLossType(StrEnum):
    MEL: str = auto()
    STFT: str = auto()
    MULTI_SCALE_MEL: str = auto()
    MULTI_SCALE_STFT: str = auto()
# EOF