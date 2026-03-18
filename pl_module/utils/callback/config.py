from dataclasses import dataclass
from typing import Optional, List, Literal
from pathlib import Path

from lightning.pytorch.callbacks import (
    Callback, ModelCheckpoint, LearningRateMonitor, ModelSummary
)

from deepaudio.environ import DEFAULT_WORKSPACE

from .debug import DebugCallback


@dataclass
class CallbackConfig:
    # Workspace and logging configuration
    workspace: str = DEFAULT_WORKSPACE
    subdir: Optional[str] = None
    name: Optional[str] = None
    checkpoint_filename: Optional[str] = None

    # Callback configuration
    # ModelSummary
    max_summary_depth: int = 2
    # SaveCheckpoint
    save_weights_only: bool = True
    # Debug
    debug_monitors: List[Literal["unused", "inf", "nan"]] = None

    def __post_init__(self):
        if self.subdir is None:
            self.subdir = "experiments"

        if self.checkpoint_filename is None:
            base_pattern = "{epoch}-{step}"
            if self.name is not None:
                self.checkpoint_filename = f"{self.name}_{base_pattern}"
            else:
                self.checkpoint_filename = f"default_{base_pattern}"

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.workspace) / self.subdir

    def create(self) -> List[Callback]:
        callbacks = []
        callbacks.append(self.model_summary_callback)
        callbacks.append(self.model_checkpoint_callback)
        callbacks.append(self.learning_rate_monitor_callback)
        if self.debug_monitors is not None:
            callbacks.append(self.debug_callback)
        return callbacks

    @property
    def model_summary_callback(self):
        return ModelSummary(max_depth=self.max_summary_depth)

    @property
    def model_checkpoint_callback(self):
        if self.checkpoint_filename is not None:
            checkpoint_dir = self.checkpoint_dir
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        return ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename=self.checkpoint_filename,
            save_weights_only=self.save_weights_only,
        )

    # Learning rate monitor
    @property
    def learning_rate_monitor_callback(self):
        return LearningRateMonitor(
            logging_interval='step',
            log_momentum=False,
            log_weight_decay=True,
        )

    # Debug
    @property
    def debug_callback(self):
        return DebugCallback(self.debug_monitors)
# EOF