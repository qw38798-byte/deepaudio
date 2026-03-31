from enum import StrEnum, auto


class GanType(StrEnum):
    Hinge = auto()
    GAN = auto()
    WGAN = auto()
    LSGAN = auto()
