from typing import Protocol
from enum import StrEnum, auto


import torch


class SchedulerConfig(Protocol):
    def create(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_iters: int | None = None
    ) -> torch.optim.lr_scheduler.LRScheduler:
        ...

    @property
    def requires_total_iters(self):
        ...


class SchedulerType(StrEnum):
    COSINE = auto()
    WARMUP = auto()