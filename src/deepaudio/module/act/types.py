from enum import StrEnum, auto


class ActType(StrEnum):
    RELU: str = auto()
    LEAKY_RELU: str = auto()
    GELU: str = auto()
    SILU: str = auto()
    TANH: str = auto()
    PRELU: str = auto()
    SIGMOID: str = auto()
    GLU: str = auto()
    SWISH: str = auto()
    SNAKE: str = auto()