from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Any, Protocol

from torch import Tensor
from torchaudio.functional import resample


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
    YTID = auto() # Youtube ID
    ASPECT_LIST = auto()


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

    def _match_channels(self, waveform: Tensor):
        match waveform.ndim:
            case 2:
                channel_dim = 0
            case 3:
                channel_dim = 1
            case _:
                raise ValueError(
                    f"Expected waveform to have 2 or 3 dimensions, got {waveform.shape}"
                )

        if self.num_channels > waveform.shape[channel_dim]:
              assert waveform.shape[channel_dim] == 1
              return waveform.repeat(*(1,) * channel_dim, self.num_channels, 1)
        elif self.num_channels < waveform.shape[channel_dim]:
              assert self.num_channels == 1
              return waveform.mean(dim=channel_dim, keepdim=False)
        return waveform

    def _match_length(self, waveform: Tensor):
        if self.duration is None:
            return waveform
        target_length = int(self.duration * self.sample_rate)
        if waveform.shape[-1] != target_length:
            assert target_length <= waveform.shape[-1] <= target_length + 1000, print(target_length, waveform.shape[-1])
            return waveform[..., :target_length]
        return waveform

    def _match_sample_rate(self, waveform: Tensor, sample_rate: int):
        if sample_rate != self.sample_rate:
            waveform = resample(waveform, sample_rate, self.sample_rate)
        return waveform

    def _match_waveform(self, waveform: Tensor, sr: int):
        waveform = self._match_sample_rate(waveform, sr)
        waveform = self._match_length(waveform)
        waveform = self._match_channels(waveform)
        return waveform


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
