import warnings
from dataclasses import asdict, is_dataclass

from torch import Tensor
from lightning import pytorch as pl

from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig, OptimizerType, SchedulerType
from deepaudio.protocol.lightning import CallbackType
from deepaudio.optim.optimizer import OptimizerConfigRegistry
from deepaudio.optim.scheduler import SchedulerConfigRegistry, SequentialSchedulerConfig
from deepaudio.model.helper import LoadModelResult

from deepaudio.lightning.mixin import CallbackMixin, OptimMixin, LogMixin



class SoundFlow(pl.LightningModule):
# Reinforced Autoregressive Flow for Audio generation with Text/reference
    def __init__(
        self,
        tiny_overfit = False,
        callback_types = ...,
        optimizer_config = None,
        scheduler_config = None
    ):
        super().__init__()