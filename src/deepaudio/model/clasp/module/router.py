from torch import Tensor, nn

from deepaudio.module.act import Act, ActType
from deepaudio.module.norm import Norm, NormType

from deepaudio.module.embedding import SinusoidalEmbedding


class Router(nn.Module):
    def __init__(
        self,
        channels: int,
        num_experts: int,
        reduction: int = 4,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        positional_embedding: bool = True,
    ):
        super().__init__()

        assert channels % reduction == 0

        if positional_embedding:
            self.positional_embedding = SinusoidalEmbedding(
                channels,
                channel_last=False,
            )
        else:
            self.positional_embedding = None

        hidden_size = channels // reduction

        self.layer = nn.Sequential(
            nn.Conv1d(
                in_channels=channels,
                out_channels=hidden_size,
                kernel_size=3,
                padding=1,
            ),
            Norm(norm_type, hidden_size),
            Act(act_type=act_type, channels=hidden_size),
            nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=3,
                padding=1,
            ),
            Norm(norm_type, hidden_size),
            Act(act_type=act_type, channels=hidden_size),
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(
                in_channels=hidden_size,
                out_channels=num_experts,
                kernel_size=1,
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: B, C, F
        if self.positional_embedding is not None:
            x = x + self.positional_embedding(x)
        return self.layer(x).squeeze(-1) # B, E
# EOF