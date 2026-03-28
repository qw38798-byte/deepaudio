from enum import StrEnum, auto


class ExpertType(StrEnum):
    LINEAR: str = auto()
    LAZY_LINEAR: str = auto()
    KAN: str = auto()
    FFN: str = auto()