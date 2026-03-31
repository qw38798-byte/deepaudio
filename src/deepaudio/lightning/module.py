import warnings

from torch import Tensor
from lightning import pytorch as pl

from deepaudio.protocol.optim import OptimizerType, SchedulerType
from deepaudio.protocol.lightning import CallbackType

from .mixin import CallbackMixin, OptimMixin, LogMixin


class LightningModule(
    CallbackMixin,
    LogMixin,
    OptimMixin,
    pl.LightningModule
):
    def __init__(
        self,
        tiny_overfit: bool = False,
        callback_types: tuple[CallbackType, ...] = (
            CallbackType.CHECKPOINT,
            CallbackType.LEARNING_RATE_MONITOR,
            CallbackType.SUMMARY,
        ),
        optimizer_type: OptimizerType = OptimizerType.ADAM,
        scheduler_types: tuple[SchedulerType, ...] = (
            SchedulerType.WARMUP,
            SchedulerType.COSINE,
        ),
        scheduler_milestones: tuple[int, ...] | None = (1_000,),
    ):
        """
        Initialize the BaseLightningModule.

        Args:
            tiny_overfit: If True, will only use a tiny fraction of the training set.
            callback_types: A tuple of CallbackType specifying the callbacks to be used.
            optimizer_type: An OptimizerType specifying the optimizer to be used.
            scheduler_types: A tuple of SchedulerType specifying the schedulers to be used.
            scheduler_milestones: A tuple of int specifying the milestones for the schedulers. If None, will not use milestones.

        """
        super().__init__()

        if scheduler_milestones is not None:
            assert len(scheduler_milestones) == len(scheduler_types) - 1

        self.tiny_overfit = tiny_overfit
        self.callback_types = callback_types
        self.optimizer_type = optimizer_type
        self.scheduler_types = scheduler_types
        self.scheduler_milestones = scheduler_milestones

        self._tiny_overfit_batch = None

    def configure_optimizers(self):
        optimizer = self.create_optimizer(self.parameters())
        scheduler = self.create_scheduler(optimizer)
        return self.build_optimizer_config(optimizer, scheduler, name="base")

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        batch = super().on_after_batch_transfer(batch, dataloader_idx)

        if not self.tiny_overfit or not self.training:
            return batch

        if self._tiny_overfit_batch is None:
            self._tiny_overfit_batch = _clone_batch(batch)
            warnings.warn("`tiny_overfit=True`: reusing the first training batch for all train steps.")

        return self._tiny_overfit_batch


def _clone_batch(batch):
    if isinstance(batch, Tensor):
        return batch.clone()
    if isinstance(batch, dict):
        return {k: _clone_batch(v) for k, v in batch.items()}
    if isinstance(batch, list):
        return [_clone_batch(v) for v in batch]
    if isinstance(batch, tuple):
        return tuple(_clone_batch(v) for v in batch)
    return batch
# EOF
