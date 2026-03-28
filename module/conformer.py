# from typing import Optional

# import torch
# from torch import nn, Tensor
# from einops.layers.torch import Rearrange

# from .linear.ffn import FFNConfig, FFN
# from .attention.vanilla import AttentionConfig, SelfAttention
# from .act import ActType


# class Conformer(nn.Module):
#     def __init__(
#         self,
#         dim: int,
#         kernel_size: int = 31,
#         dim_feedforward: Optional[int] = None,
#         num_heads: int = 8,
#         num_kv_heads: int = None,
#         dim_head: int = 64,
#         dropout: float = 0.1,
#         *,
#         film: nn.Module = None
#     ):
#         super().__init__()

#         if dim_feedforward is None:
#             dim_feedforward = dim * 4

#         self.film = film

#         self.stage1 = nn.ModuleDict({
#             "norm": nn.LayerNorm(dim),
#             "ffn": FFN(FFNConfig(
#                 in_features=dim,
#                 out_features=dim,
#                 dim_feedforward=dim_feedforward,
#                 num_layers=2,
#                 act_type=ActType.SWISH,
#                 dropout=dropout,
#             ))
#         })

#         self.stage2 = nn.ModuleDict({
#             "norm": nn.LayerNorm(dim, elementwise_affine=film is None),
#             "self_attn": SelfAttention(AttentionConfig(
#                 dim=dim,
#                 num_heads=num_heads,
#                 num_kv_heads=num_kv_heads,
#                 dim_head=dim_head,
#                 dropout=dropout
#             ))
#         })

#         self.stage3 = nn.ModuleDict({
#             "norm": nn.LayerNorm(dim),
#             "conv": nn.Sequential(
#                 Rearrange("b t d -> b d t"),
#                 nn.Conv1d( # Pointwise Conv
#                     in_channels=dim,
#                     out_channels=2*dim,
#                     kernel_size=1,
#                 ),
#                 nn.GLU(dim=1),
#                 nn.Conv1d(
#                     in_channels=dim,
#                     out_channels=dim,
#                     kernel_size=kernel_size,
#                     padding=kernel_size // 2,
#                     groups=dim,
#                 ),
#                 nn.SiLU(),
#                 nn.Conv1d(
#                     in_channels=dim,
#                     out_channels=dim,
#                     kernel_size=1,
#                 ),
#                 nn.Identity() if dropout is None else nn.Dropout1d(dropout),
#                 Rearrange("b d t -> b t d")
#                 )
#         })

#         self.stage4 = nn.ModuleDict({
#             "norm": nn.LayerNorm(dim),
#             "ffn":  FFN(FFNConfig(
#                 in_features=dim,
#                 out_features=dim,
#                 dim_feedforward=dim_feedforward,
#                 num_layers=2,
#                 act_type=ActType.SWISH,
#                 dropout=dropout,
#             ))
#         })

#     def forward(self, x: Tensor, condition: Tensor = None):
#         res = x
#         x = self.stage1["norm"](x)
#         x = 0.5 * self.stage1["ffn"](x) + res

#         res = x
#         if condition is None:
#             x = self.stage2["norm"](x)
#             x = self.stage2["self_attn"](x) + res
#         else:
#             scale_and_shift: Tensor = self.film(condition)[:, None]
#             alpha, beta, gamma = scale_and_shift.chunk(3, dim=-1)
#             x = self.stage2["norm"](x) * (1 + torch.tanh(alpha)) + beta
#             x = self.stage2["self_attn"](x) * (1 + torch.tanh(gamma)) + res

#         res = x
#         x = self.stage3["norm"](x)
#         x = self.stage3["conv"](x) + res

#         res = x
#         x = self.stage4["norm"](x)
#         x = 0.5 * self.stage4["ffn"](x) + res
#         return x
# # EOF