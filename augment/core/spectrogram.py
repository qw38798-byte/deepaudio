from torchaudio import transforms as T

from .types import AugmentType
from .registry import AugmentRegistry


@AugmentRegistry.register(AugmentType.PITCH_SHIFT)
class PitchShift(T.PitchShift):
    ...


@AugmentRegistry.register(AugmentType.TIME_MASKING)
class TimeMasking(T.TimeMasking):
    ...
