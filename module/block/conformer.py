from typing import Optional

import torch
from torch import nn, Tensor

from deepaudio.module.attention import SelfAttention
from deepaudio.module.projector import FFN
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.module.wrapper import FormatAdapter


class ConvWrapper(FormatAdapter):
    def __init__(self, module: nn.Conv1d):
        super().__init__(
            module=module,
            input_pattern="b t c",
            output_pattern="b c t",
            revert=True,
        )


class ConvolutionModule(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()
        assert kernel_size % 2 == 1

        self.hidden_size = hidden_size
        self.kernel_size = kernel_size

        self.layer_norm = nn.LayerNorm(hidden_size)

        self.pointwise_conv1 = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size * 2,
            kernel_size=1
        )

        self.glu = nn.GLU(dim=1)

        self.depthwise_conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=hidden_size,
        )

        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.swish = nn.SiLU()

        self.pointwise_conv2 = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = x.transpose(1, 2)

        x = self.pointwise_conv1(x)
        x = self.glu(x)
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.swish(x)
        x = self.pointwise_conv2(x)  # (batch, d_model, seq_len)

        x = x.transpose(1, 2)
        x = self.dropout(x)
        return x


class ConformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        head_dim: int = 128,
        num_heads: int = 8,
        num_kv_heads: int = None,
        *,
        expansion_rate: Optional[int] = None,
        dynamic: bool = False,
        manifold_constrained: bool = True,
        **attn_kwargs
    ):
        super().__init__()

        assert kernel_size % 2 == 1
        def hc(module):
            return HyperConnection(
                module,
                expansion_rate=expansion_rate,
                dynamic=dynamic,
                hidden_size=hidden_size,
                manifold_constrained=manifold_constrained,
            )

        self.ffn_in = hc(FFN.from_kwargs(
            in_features=hidden_size,
            out_features=hidden_size,
        ))

        self.attn = hc(SelfAttention(
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=None,
            causal=False,
            **attn_kwargs
        ))

        if kernel_size <= 15:
            self.conv = hc(ConvWrapper(nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            )))
        else:
            self.conv = hc(ConvolutionModule(
                hidden_size=hidden_size,
                kernel_size=kernel_size,
            ))

        self.ffn_out = hc(FFN.from_kwargs(
            in_features=hidden_size,
            out_features=hidden_size,
        ))

    def forward(
        self,
        x: torch.Tensor,
        **kwargs
    ) -> Tensor:
        x, *_ = self.ffn_in(x)

        x, *_ = self.attn(x, **kwargs)
        x, *_ = self.conv(x)
        x, *_ = self.ffn_out(x)
        return x
# EOF