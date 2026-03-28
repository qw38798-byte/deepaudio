from enum import StrEnum, auto


class AugmentType(StrEnum):
    SWAP_CHANNELS: str = auto()
    NOISE: str = auto()
    GAIN: str = auto()
    REVERB: str = auto()

    PITCH_SHIFT: str = auto()
    TIME_MASKING: str = auto()

    MP3: str = auto()
