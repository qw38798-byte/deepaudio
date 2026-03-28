from torch import nn, Tensor

from deepaudio.module import NormType, Norm, ActType, Act
from deepaudio.module.dirichlet_tempering import ADT


class Router(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        norm_type: NormType = NormType.RMS,
        act_type: ActType = ActType.SILU,
        use_adt: bool = False,
        **adt_kwargs
    ):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            Norm(norm_type, hidden_size),
            Act(act_type),
            nn.Linear(hidden_size, num_experts),
        )

        self.gate = ADT.from_kwargs(
            num_experts=num_experts,
            **adt_kwargs
        )

        if not use_adt:
            self.gate.disable()

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch_size, channels)
        logits: Tensor = self.layer(x) # (batch_size, num_experts)
        return self.gate(logits) # (batch_size, num_experts)
# EOF