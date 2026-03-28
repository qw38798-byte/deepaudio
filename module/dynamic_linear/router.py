from torch import nn, Tensor
from einops import reduce

from ..act import ActType, Act
from ..dirichlet_tempering import ADT
from ..norm import NormType, Norm


class ADTRouter(nn.Module):
    def __init__(
        self,
        channels: int,
        num_experts: int,
        norm_type: NormType = NormType.RMS,
        act_type: ActType = ActType.SILU,
        **adt_kwargs
    ):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(channels, channels),
            Norm(norm_type, channels),
            Act(act_type),
            nn.Linear(channels, num_experts),
        )

        self.gate = ADT.from_kwargs(
            num_experts=num_experts,
            **adt_kwargs
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch_size, ..., channels)
        logits: Tensor = self.layer(x) # (batch_size, ... , num_experts)
        logits = reduce(logits, "b ... e -> b e", "mean")
        return self.gate(logits) # (batch_size, num_experts)
# EOF