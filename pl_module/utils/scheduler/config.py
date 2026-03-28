from enum import StrEnum, auto
from typing import Literal, ClassVar, Dict, Any
from dataclasses import dataclass, field

from torch import optim
from torch.optim import lr_scheduler


class SchedulerType(StrEnum):
    COSINE = auto()


@dataclass
class SchedulerConfig:
    name: SchedulerType
    scheduler_kwargs: Dict[str, Any] = field(default_factory=dict)
    interval: Literal["step", "epoch"] = "step"
    frequency: int = 1
    warmup_iters: int = 1000
    warmup_factor: float = 1e-2

    _SCHEDULER_MAP: ClassVar[Dict[SchedulerType, Any]] = {
        SchedulerType.COSINE: lr_scheduler.CosineAnnealingLR,
    }

    _DEFAULT_KWARGS: ClassVar[Dict[SchedulerType, Any]] = {
        SchedulerType.COSINE: { "T_max": 100_00 }
    }

    def __post_init__(self):
        self.name = str(self.name)

    def _resolve_name(self) -> SchedulerType:
        if isinstance(self.name, SchedulerType):
            return self.name
        try:
            return SchedulerType[self.name]
        except KeyError:
            return SchedulerType(self.name)

    def _create_warmup_scheduler(self, optimizer: optim.Optimizer):
        return lr_scheduler.LinearLR(
            optimizer,
            start_factor=self.warmup_factor,
            total_iters=self.warmup_iters
        )

    def _create_main_scheduler(self, optimizer: optim.Optimizer):
        name = self._resolve_name()
        return self._SCHEDULER_MAP[name](
            optimizer,
            **(self._DEFAULT_KWARGS[name] | self.scheduler_kwargs)
        )

    def create(self, optimizer: optim.Optimizer):
        warmup_scheduler = self._create_warmup_scheduler(optimizer)
        main_scheduler = self._create_main_scheduler(optimizer)
        return lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[self.warmup_iters]
        )
