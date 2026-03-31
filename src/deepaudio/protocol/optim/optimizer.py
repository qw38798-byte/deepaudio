from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol
from enum import StrEnum, auto

import torch


class Optimizer(Protocol):
    def __init__(self, params, **kwargs) -> torch.optim.Optimizer:
        ...


@dataclass
class OptimizerConfig(ABC):

    @abstractmethod
    def create(self, params, **kwargs) -> Optimizer:
        ...


class OptimizerType(StrEnum):
    SGLD = auto()