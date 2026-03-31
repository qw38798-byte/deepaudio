from typing import Protocol
from enum import StrEnum, auto

import torch


class Optimizer(Protocol):
    def __init__(self, params, **kwargs) -> torch.optim.Optimizer:
        ...


class OptimizerType(StrEnum):
    ADAM = auto()
    ADAMW = auto()
    SGLD = auto()