from dataclasses import dataclass

from torch.optim.lr_scheduler import CosineAnnealingLR

from deepaudio.protocol.optim import SchedulerType

from .registry import SchedulerConfigRegistry


@SchedulerConfigRegistry.register(SchedulerType.COSINE)
@dataclass
class CosineLR(CosineAnnealingLR):
    T_max: int = 10_000
    eta_min: float = 1e-2

    def create(
        self,
        optimizer,
        last_epoch: int = -1,
        *,
        total_iters: int | None = None,
    ):
        return CosineAnnealingLR(
            optimizer,
            T_max=self.T_max,
            eta_min=self.eta_min,
            last_epoch=last_epoch
        )

    @property
    def requires_total_iters(self):
        return False
# EOF