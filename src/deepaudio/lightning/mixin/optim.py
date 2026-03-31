from collections.abc import Iterable
from dataclasses import replace

from torch import Tensor
from torch.optim import Optimizer
from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig


class OptimMixin:
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig

    def update_optimizer_config(self, **kwargs):
        self.optimizer_config = replace(
            self.optimizer_config,
            **kwargs,
        )

    def create_optimizer(
        self,
        parameters: Iterable[Tensor],
        **kwargs,
    ) -> Optimizer:
        if kwargs:
            self.update_optimizer_config(**kwargs)
        return self.optimizer_config.create(parameters)

    def update_scheduler_config(self, **kwargs):
        self.scheduler_config = replace(
            self.scheduler_config,
            **kwargs
        )

    def create_scheduler(
        self,
        optimizer,
        last_epoch: int = -1,
        **kwargs,
    ):
        if kwargs:
            self.update_scheduler_config(**kwargs)

        return self.scheduler_config.create(
            optimizer,
            last_epoch=last_epoch,
        )

    def build_optimizer_config(
        self,
        optimizer,
        scheduler = None,
        name: str = None,
    ):
        config_dict = {"optimizer": optimizer}

        if scheduler is not None:
            config_dict["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": 1,
                "frequency": "step",
                "name": name
            }
        return config_dict
