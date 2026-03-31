from torch import Tensor

from .model import Model


class Separator(Model):
    num_channels: int
    sample_rate: int
    sources: list[str]
    def forward(self, mixture: Tensor) -> dict[str, Tensor]:
        ...
# EOF