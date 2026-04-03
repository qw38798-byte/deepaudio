from torch import nn, Tensor

from .mixin import SkipConnectionMixin, SkipMode
from ..norm import NormType, Norm
from ..act import ActType, Act


class SkipConnection1d(SkipConnectionMixin, nn.Module):
    def __init__(
        self,
        channels: int,
        skip_mode: SkipMode,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
    ):
        super().__init__()

        self._skip_mode = skip_mode

        self.layer = nn.Sequential(
            Norm(norm_type, self.skip_out_channels(channels)),
            Act(act_type),
            nn.Conv1d(
                in_channels=self.skip_out_channels(channels),
                out_channels=channels,
                kernel_size=3,
                padding=1,
            ),
        )

    @property
    def skip_mode(self) -> SkipMode:
        return self._skip_mode

    def forward(self, x: Tensor, skip: Tensor | None) -> Tensor:
        if skip is None:
            if self.skip_mode != SkipMode.NONE:
                raise ValueError(
                    f"Skip mode {self.skip_mode} requires skip tensor."
                )
        # b c t
        else:
            x = self.merge_skip(x, skip)
        return self.layer(x)
