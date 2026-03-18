from typing import Protocol

from lightning.pytorch.loggers import Logger, TensorBoardLogger
from .utils.config import OptimizerConfig, SchedulerConfig
from .utils.batch_processor.interfaces import BatchProcessor


class LightningModule(Protocol):
    _optimizer_config: OptimizerConfig
    _scheduler_config: SchedulerConfig
    _batch_processor: BatchProcessor

    device: str = "cpu"
    logger: Logger | TensorBoardLogger

    global_step: int

    def log_dict(self, *args, **kwargs):
        ...

    def save_hyperparameters(self, *args, **kwargs):
        ...

    @property
    def optimizer_config(self):
        ...

    @property
    def scheduler_config(self):
        ...

    @property
    def batch_processor(self):
        ...
# EOF