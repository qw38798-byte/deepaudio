from enum import StrEnum, auto


class NormType(StrEnum):
    RMS: str = auto()
    BATCH: str = auto()
    BATCH_1D: str = auto()
    BATCH_2D: str = auto()
    BATCH_3D: str = auto()
    GROUP: str = auto()
    GROUP_32: str = auto()
    LAYER: str = auto()
    INSTANCE_2D: str = auto()
