from enum import StrEnum, auto
from .core.types import AugmentType


class PresetType(StrEnum):
    CodecType: str = auto()
    MSS: str = auto()
    MSR: str = auto()
# EOF
