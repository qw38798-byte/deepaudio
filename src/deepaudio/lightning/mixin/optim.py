from typing import Any, Iterable
from dataclasses import replace

from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import SequentialLR

from deepaudio.protocol.optim import SchedulerConfig, OptimizerType, SchedulerType
from deepaudio.optim.optimizer import OptimizerRegistry
from deepaudio.optim.scheduler import SchedulerConfigRegistry


class OptimMixin:
    optimizer_type: OptimizerType
    _optimizer_kwargs: dict[str, Any] | None

    scheduler_types: tuple[SchedulerType, ...] | SchedulerType
    scheduler_milestones: tuple[int, ...] | None
    _scheduler_configs: dict[SchedulerType, SchedulerConfig] | None

    def _default_optimizer_kwargs(self):
        default_kwargs = {
            "lr": 1e-4
        }

        match self.optimizer_type:
            case OptimizerType.ADAMW:
                default_kwargs["weight_decay"] = 1e-4

        return default_kwargs

    def update_optimizer_kwargs(self, **kwargs):
        if self._optimizer_kwargs is None:
            self._optimizer_kwargs = self._default_optimizer_kwargs()

        self._optimizer_kwargs |= kwargs

    def create_optimizer(
        self,
        parameters: Iterable[Tensor],
        **kwargs,
    ) -> Optimizer:
        self.update_optimizer_kwargs(**kwargs)
        return OptimizerRegistry.get(self.optimizer_type)(parameters, **self._optimizer_kwargs)

    def _get_scheduler_config(self, scheduler_type: SchedulerType):
        if scheduler_type not in self._scheduler_configs:
            self._scheduler_configs[scheduler_type] = SchedulerConfigRegistry.get(name=scheduler_type)()
        return self._scheduler_configs[scheduler_type]

    def update_scheduler_kwargs(self, scheduler_type: SchedulerType, **kwargs):
        self._scheduler_configs[scheduler_type] = replace(
            self._get_scheduler_config(scheduler_type),
            **kwargs
        )

    def create_scheduler(
        self,
        optimizer,
        last_epoch: int = -1,
        **kwargs_per_scheduler: dict[SchedulerType, dict[str, Any]],
    ):
        for scheduler_type, kwargs in kwargs_per_scheduler.items():
            self.update_scheduler_kwargs(scheduler_type, **kwargs)

        schedulers = []

        total_iters = None
        for i, scheduler_type in enumerate(self.scheduler_types):
            if self.scheduler_milestones is not None:
                if i == 0:
                    total_iters = self.scheduler_milestones[0]
                elif 0 < i < len(self.scheduler_milestones) - 1:
                    total_iters = self.scheduler_milestones[i] - self.scheduler_milestones[i - 1]
            schedulers.append(
                self._scheduler_configs[scheduler_type].create(
                    optimizer,
                    total_iters=total_iters,
                    last_epoch=last_epoch
                )
            )

        return SequentialLR(
            optimizer,
            schedulers=schedulers,
            milestones=self.scheduler_milestones,
            last_epoch=last_epoch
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
