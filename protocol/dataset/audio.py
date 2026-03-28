from typing import Protocol
from dataclasses import dataclass
from typing import Any
from enum import StrEnum, auto

from torch import Tensor


class MetadataKey(StrEnum):
    PATH = auto()
    TEXT = auto()
    CAPTION = auto()
    SOURCE = auto()
    GENRE = auto()
    MOOD = auto()
    INSTRUMENT = auto()
    DATASET = auto()
    INDEX = auto()
    SAMPLE_RATE = auto()


class SampleSchema(StrEnum):
    """In-memory sample organization, not file codec/format."""
    MIXTURE: str = auto()
    DRY: str = auto()
    STACKED: str = auto()


@dataclass
class Bundle:
    waveform: Tensor
    metadata: dict[MetadataKey, Any]
    schema: SampleSchema | None = None


class AudioDataset(Protocol):
    schema: SampleSchema | None = None
    sample_rate: int | None = None
    duration: float | None = None

    def __len__(self) -> int:
        """Return dataset size."""
        ...

    def __getitem__(self, sample_index: int) -> Bundle:
        ...

    # def load_track(self, sample_index: int) -> Track: ...

    def to_named_waveforms(self, stacked_waveforms: Tensor) -> dict[str, Tensor]:
        ...
# EOF
