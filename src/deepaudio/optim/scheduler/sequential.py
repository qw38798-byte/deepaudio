from dataclasses import dataclass

from torch.optim.lr_scheduler import SequentialLR

from deepaudio.protocol.optim import SchedulerConfig


@dataclass
class SequentialSchedulerConfig:
    scheduler_configs: tuple[SchedulerConfig, ...]
    milestones: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.milestones is not None:
            assert len(self.milestones) == len(self.scheduler_configs) - 1

    def create(
        self,
        optimizer,
        *,
        total_iters: int | None = None,
        last_epoch: int = -1,
    ):
        schedulers = []

        for i, scheduler_config in enumerate(self.scheduler_configs):
            scheduler_total_iters = None
            if self.milestones is not None and scheduler_config.requires_total_iters:
                if i == 0:
                    scheduler_total_iters = self.milestones[0]
                elif i < len(self.scheduler_configs) - 1:
                    scheduler_total_iters = self.milestones[i] - self.milestones[i - 1]

            schedulers.append(
                scheduler_config.create(
                    optimizer,
                    total_iters=scheduler_total_iters,
                    last_epoch=last_epoch,
                )
            )

        if len(schedulers) == 1:
            return schedulers[0]

        return SequentialLR(
            optimizer,
            schedulers=schedulers,
            milestones=self.milestones,
            last_epoch=last_epoch,
        )
