from enum import StrEnum, auto


class MODEL(StrEnum):
    Hinge = auto()
    GAN = auto()
    WGAN = auto()
    LSGAN = auto()
