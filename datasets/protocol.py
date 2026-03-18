from typing import Protocol

from torch import Tensor


class SegmentDataset(Protocol):
    num_channels: int
    sample_rate: int
    duration: float

    def get_random_segment(self) -> Tensor: ...


class NamedDataset(SegmentDataset):
    def random_choice(self, source: str) -> Tensor: ...


class AudioAugment(Protocol):
    def __call__(self, waveform: Tensor) -> Tensor: ...