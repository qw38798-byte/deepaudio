from torchaudio import transforms as T

from .types import AUGMENT
from .registry import AugmentRegistry


@AugmentRegistry.register(AUGMENT.PITCH_SHIFT)
class PitchShift(T.PitchShift):
    ...


@AugmentRegistry.register(AUGMENT.TIME_MASKING)
class TimeMasking(T.TimeMasking):
    ...
