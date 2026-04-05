import warnings
from dataclasses import asdict, is_dataclass

from torch import nn, Tensor
from lightning import pytorch as pl

from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig, OptimizerType, SchedulerType
from deepaudio.protocol.lightning import CallbackType
from deepaudio.optim.optimizer import OptimizerConfigRegistry
from deepaudio.optim.scheduler import SchedulerConfigRegistry, SequentialSchedulerConfig
from deepaudio.model.helper import LoadModelResult

from .mixin import CallbackMixin, OptimMixin, LogMixin


class MiniLightningModule(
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
    ):
        super().__init__()

        self.tiny_overfit = tiny_overfit
        self.callback_types = callback_types

        self._callback_kwargs = None
        self._tiny_overfit_batch = None

    def on_train_batch_start(self, batch, batch_idx: int):
        if self.tiny_overfit and self._tiny_overfit_batch is None:
            self._tiny_overfit_batch = _clone_batch(batch)
            warnings.warn("`tiny_overfit=True`: reusing the first training batch for all train steps.")

        return super().on_train_batch_start(batch, batch_idx)

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        batch = super().on_after_batch_transfer(batch, dataloader_idx)

        if not self.tiny_overfit or not self.training:
            return batch

        if self._tiny_overfit_batch is None:
            return batch

        return self._tiny_overfit_batch

    def log_load_model_result(
        self,
        result: LoadModelResult,
        key: str = None
    ):
        model = result.model

        if key is None:
            key = "default_model"

        if hasattr(self.model, "config") and is_dataclass(self.model.config):
            model_kwargs = asdict(self.model.config)
        else:
            model_kwargs = {}
            warnings.warn(
                f"{type(model)} does not have a config yet."
            )

        self.hparams.update({
            key: {
                "name": model.__class__.__name__,
                "kwargs": model_kwargs,
                "missing_keys": result.missing_keys,
                "unexpected_keys": result.unexpected_keys,
            }
        })

    @staticmethod
    def freeze_module(module: nn.Module):
        for param in module.parameters():
            param.requires_grad = False


class LightningModule(MiniLightningModule):
    def __init__(
        self,
        optimizer_config: OptimizerConfig | None = None,
        scheduler_config: SchedulerConfig | None = None,
        **lightning_kwargs
    ):
        """
        Initialize the BaseLightningModule.

        Args:
            tiny_overfit: If True, will only use a tiny fraction of the training set.
            callback_types: A tuple of CallbackType specifying the callbacks to be used.
            optimizer_config: Optimizer configuration object.
            scheduler_config: Scheduler configuration object.

        """
        super().__init__(**lightning_kwargs)

        if optimizer_config is None:
            optimizer_config = OptimizerConfigRegistry.get(OptimizerType.ADAM)(lr=1e-4)
        if scheduler_config is None:
            scheduler_config = SequentialSchedulerConfig(
                scheduler_configs=(
                    SchedulerConfigRegistry.get(SchedulerType.WARMUP)(),
                    SchedulerConfigRegistry.get(SchedulerType.COSINE)(),
                ),
                milestones=(1_000,),
            )

        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config

    def configure_optimizers(self):
        optimizer = self.create_optimizer(self.parameters())
        scheduler = self.create_scheduler(optimizer)
        return self.build_optimizer_config(optimizer, scheduler, name="base")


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
