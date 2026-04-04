from typing import Protocol

from torch import nn

from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig


class Component:
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig
