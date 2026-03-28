import warnings
from typing import Iterable, Dict, Any, ClassVar
from enum import StrEnum, auto
from dataclasses import dataclass, field

from torch import optim

from .sgld import SGLD

try:
    from .muon import MuonWithAdamW
except ImportError:
    warnings.warn(
        f"Install torch >= 2.9.0 to enable MuonWithAdamW."
    )
    MuonWithAdamW = None


class OptimizerType(StrEnum):
    ADAM = auto()
    ADAMW = auto()
    SGD = auto()
    SGLD = auto()
    MUON = auto()


@dataclass
class OptimizerConfig:
    name: OptimizerType
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)

    _OPTIMIZER_MAP: ClassVar[Dict[OptimizerType, type]] = {
        OptimizerType.ADAM: optim.Adam,
        OptimizerType.ADAMW: optim.AdamW,
        OptimizerType.SGD: optim.SGD,
        OptimizerType.SGLD: SGLD,
        OptimizerType.MUON: MuonWithAdamW
    }

    def __post_init__(self):
        self.name = str(self.name)

    def _resolve_name(self) -> OptimizerType:
        if isinstance(self.name, OptimizerType):
            return self.name
        try:
            return OptimizerType[self.name]
        except KeyError:
            return OptimizerType(self.name)

    def create(self, params: Iterable, **new_kwargs) -> optim.Optimizer:
        optimizer_cls = self._OPTIMIZER_MAP[self._resolve_name()]
        return optimizer_cls(params, **(self.optimizer_kwargs | new_kwargs))
# EOF
