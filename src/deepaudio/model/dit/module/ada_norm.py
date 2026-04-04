from torch import nn, Tensor

from deepaudio.module.projector import FFN
from deepaudio.module.attention import Attention
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.module.modulation.mixin import AlignMixin

from deepaudio.model.utils import zero_init

from .config import BlockConfig


class AdaSelfAttn(AlignMixin, nn.Module):
    def __init__(
        self,
        config: BlockConfig
    ):
        super().__init__()

        self.adaLN = FFN(
            in_features=config.hidden_size,
            out_features=config.hidden_size * 3
        )
        zero_init(self.adaLN)

        # Self-attention (标准，不用mHC)
        self.norm = nn.LayerNorm(config.hidden_size, elementwise_affine=False)
        self.attn = Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            rope_theta=config.rope_theta,
        )

    def forward(
        self,
        x: Tensor,
        condition: Tensor
    ):
        shift_msa, scale_msa, gate_msa = self.adaLN(condition).chunk(3, dim=1)

        # Self-attention with adaLN (标准路径)
        x_norm = modulate(self.norm(x), shift_msa, scale_msa)
        attn_out, *_ = self.attn(x_norm, x_norm, x_norm)
        return gate_msa.unsqueeze(1) * attn_out


class AdaFFN(nn.Module):
    def __init__(
        self,
        config: BlockConfig,
    ):
        super().__init__()

        self.adaLN = FFN(
            in_features=config.hidden_size,
            out_features=config.hidden_size * 3
        )
        zero_init(self.adaLN)

        self.norm = nn.LayerNorm(config.hidden_size, elementwise_affine=False)
        self.ffn = FFN(
            in_features=config.hidden_size,
            out_features=config.hidden_size,
            dropout=config.dropout
        )

    def forward(
        self,
        x: Tensor,
        condition: Tensor
    ):
        shift_ffn, scale_ffn, gate_ffn = self.adaLN(condition).chunk(3, dim=1)

        # Self-attention with adaLN (标准路径)
        x_norm = modulate(self.norm(x), shift_ffn, scale_ffn)
        return self.ffn(x_norm) * gate_ffn.unsqueeze(1)


class AdaBlock(nn.Module):
    """Classic DiT block with adaLN (Adaptive Layer Normalization) and optional mHC"""

    def __init__(self, config: BlockConfig):
        super().__init__()

        self.config = config

        self.residual_attn = HyperConnection(
            AdaSelfAttn(config),
            **config.hc_kwargs
        )

        self.residual_ffn = HyperConnection(
            AdaFFN(config),
            **config.hc_kwargs
        )

    def forward(
        self,
        x: Tensor,
        condition: Tensor
    ):
        # 生成6个仿射变换参数
        x = self.residual_attn(x, condition)
        x = self.residual_ffn(x, condition)
        return x


def modulate(
    x: Tensor,
    shift:Tensor,
    scale: Tensor
):
    """
    Adaptive Layer Normalization modulation

    Args:
        x: (B, seq_len, hidden_dim)
        shift: (B, hidden_dim)
        scale: (B, hidden_dim)

    Returns:
        Modulated x: (B, seq_len, hidden_dim)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)