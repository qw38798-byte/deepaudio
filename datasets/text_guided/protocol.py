from typing import Literal
from enum import StrEnum, auto
from dataclasses import dataclass

from torch import Tensor
from deepaudio.protocol.dataset import SampleSchema, Bundle

from .types import SourceName


class TaskName(StrEnum):
    INPAINTING = auto()
    SEPARATION = auto()
    RECOMPOSITION = auto()


@dataclass
class Request:
    primary_schema: SampleSchema | None = None
    context_schema: SampleSchema | None = None
    requires_context: bool = False
    requires_metadata: bool = False
    #
    max_num_retries: int | None = None
    max_num_sources: int = 4

    def __post_init__(self):
        if self.max_num_sources < 1:
            raise ValueError("max_num_sources must be >= 1")
        if self.max_num_retries is None:
            self.max_num_retries = 4 * self.max_num_sources
        elif self.max_num_retries < 1:
            raise ValueError("max_num_retries must be >= 1")


@dataclass
class BundleSet:
    primary: Bundle | None = None
    contexts: list[Bundle] | None = None


@dataclass
class Triplet:
    input_waveform: Tensor
    prompt: str
    target_waveform: Tensor


@dataclass
class Instruction:
    scope: Literal["for", "except"]
    source: SourceName
    operation: str
# EOF
