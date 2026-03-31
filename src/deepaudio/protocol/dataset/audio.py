from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, Protocol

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
    SOURCES = auto()


class SampleSchema(StrEnum):
    """
    In-memory organization of an audio sample or bundle.

    This describes how the returned waveform tensor should be interpreted in
    memory. It does not describe the on-disk file codec or container format.
    """
    MIXTURE: str = auto()
    DRY: str = auto()
    STACKED: str = auto()


@dataclass
class Bundle:
    """
    A single dataset sample with waveform payload and structured metadata.

    Attributes:
        waveform: The primary audio tensor for this sample.
        metadata: Structured metadata keyed by `MetadataKey`.
        schema: In-memory organization of `waveform`, e.g. mixture, dry source,
            or stacked multi-source audio.
    """
    waveform: Tensor
    metadata: dict[MetadataKey, Any]
    schema: SampleSchema | None = None


class Dataset(Protocol):
    """Minimal indexable dataset protocol."""

    def __len__(self) -> int:
        """Return dataset size."""
        ...

    def __getitem__(self, sample_index: int) -> Bundle:
        ...


class AudioDataset(Dataset):
    """
    Protocol for datasets that return segment-level audio `Bundle` samples.

    In this codebase, `AudioDataset` already implies segment sampling support.
    The common contract is:
    - indexable access via `__getitem__`
    - core audio/sample metadata
    - random segment sampling via `get_random_segment`
    """
    num_channels: int
    sample_rate: int | None = None
    duration: float | None = None
    schema: SampleSchema | None = None

    def get_random_segment(self) -> Tensor:
        """Sample a random audio segment from the dataset."""
        ...


class NamedAudioDataset(AudioDataset):
    """
    Audio dataset protocol for datasets with stable source names.

    This extension is for datasets where stacked source tensors can be mapped
    to `{source_name: waveform}` dictionaries, and where source-conditioned
    random sampling is meaningful.
    """
    sources: tuple[str, ...] | list[str]

    def to_named_waveforms(self, stacked_waveforms: Tensor) -> dict[str, Tensor]:
        """Convert a stacked waveform tensor into source-name keyed waveforms."""
        ...

    def sample_by_source(self, source: str) -> Tensor:
        """Sample a random segment for a named source."""
        ...
# EOF
