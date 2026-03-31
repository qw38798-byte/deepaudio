from dataclasses import dataclass
from pathlib import Path

from lightning.pytorch.callbacks import (
    Callback,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)

from deepaudio.environ import DEFAULT_WORKSPACE
from deepaudio.protocol.lightning import CallbackType

from .registry import CallbackConfigRegistry


@CallbackConfigRegistry.register(CallbackType.LEARNING_RATE_MONITOR)
@dataclass
class LearningRateMonitorConfig:
    logging_interval: str = "step"
    log_momentum: bool = False
    log_weight_decay: bool = True

    def create(self):
        return LearningRateMonitor(
            logging_interval=self.logging_interval,
            log_momentum=self.log_momentum,
            log_weight_decay=self.log_weight_decay,
        )


@CallbackConfigRegistry.register(CallbackType.SUMMARY)
@dataclass
class SummaryCallbackConfig:
    max_depth: int = 2

    def create(self) -> Callback:
        return ModelSummary(max_depth=self.max_depth)


@CallbackConfigRegistry.register(CallbackType.CHECKPOINT)
@dataclass
class CheckpointCallbackConfig:
    workspace: str = DEFAULT_WORKSPACE
    subdir: str = "default_subdir"
    run_name: str | None = None
    filename: str | None = None
    save_weights_only: bool = True

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.workspace) / self.subdir

    @property
    def resolved_filename(self) -> str:
        if self.filename is not None:
            return self.filename

        base_pattern = "{epoch}-{step}"
        if self.run_name is None:
            return base_pattern
        return f"{self.run_name}_{base_pattern}"

    def create(self) -> Callback:
        checkpoint_dir = self.checkpoint_dir
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename=self.resolved_filename,
            save_weights_only=self.save_weights_only,
        )
