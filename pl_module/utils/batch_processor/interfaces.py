from enum import StrEnum, auto
from typing import Protocol, Tuple, Dict

from torch import Tensor


class BatchLayout(StrEnum):
    # (waveform,)
    ANONYMOUS = auto()

    # (waveform, label)
    ATTRIBUTED = auto()

    # (input_waveform, target_waveform)
    PAIR = auto()

    # (input_waveform, target_waveform, label)
    CONDITION = auto()


class Remixer(Protocol):
    def remix(self, track: Tensor) -> Tensor:
        ...


class BatchProcessor:
    def parse(self, batch: Tuple[Tensor, ...]) -> Dict[str, Tensor]:
        return batch

    def prepare(self, batch_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return batch_dict

    def create_collate_fn(*args, **kwargs): ...

    def __call__(self, batch: Tuple[Tensor, ...]):
        return self.prepare(self.parse(batch))
# EOF