from enum import StrEnum, auto
from typing import Callable, Any


class DatasetName(StrEnum):
    MUSDB_HQ: str = auto()
    RAWSTEMS: str = auto()
    BTPAB: str = auto()
    URBAN: str = auto()
    DAPS: str = auto()
    DNS4: str = auto()
    COMMON_VOICE: str = auto()
    VCTK: str = auto()
    JAMENDO: str = auto()
    AUDIOSET: str = auto()
    DAC: str = auto()


class SubsetName(StrEnum):
    TRAIN: str = auto()
    VALID: str = auto()
    TEST: str = auto()


class TaskType(StrEnum):
    MUSIC_SOURCE_SEPARATION = auto()
    TEXT_TO_AUDIO = auto()
    CONDITIONAL_SOURCE_SEPARATION = auto()
    AUDIO_TAGGING = auto()


EvalFunc = Callable[[Any], dict[str, float]]