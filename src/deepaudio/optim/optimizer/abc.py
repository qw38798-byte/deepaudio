from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch.optim import Optimizer


@dataclass
class OptimizerConfig(ABC):

    @abstractmethod
    def create(self, params, **kwargs) -> Optimizer:
        ...