from dataclasses import dataclass

from torch.optim.lr_scheduler import LinearLR

from deepaudio.protocol.optim import SchedulerType

from .registry import SchedulerConfigRegistry


@SchedulerConfigRegistry.register(SchedulerType.WARMUP)
@dataclass
class WarmupLR(LinearLR):
    start_factor: float = 1e-1
    end_factor: float = 1.0

    def create(
        self,
        optimizer,
        last_epoch: int = -1,
        *,
        total_iters: int | None = None,
    ):
        return LinearLR(
            optimizer,
            start_factor=self.start_factor,
            end_factor=self.end_factor,
            last_epoch=last_epoch,
            total_iters=total_iters,
        )

    @property
    def requires_total_iters(self):
        return True
# EOF