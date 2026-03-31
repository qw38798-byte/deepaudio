from dataclasses import dataclass

from torch import nn, Tensor
from typing import Tuple
from einops import rearrange

from ..utils import ConvBlock, ConvTransposeBlock
from ..band import band_split, band_cat, bandwidth_list
from ..transformer.vanilla import (
    EncoderBlock as SelfAttention,
    DecoderBlock as CrossAttention,
)


@dataclass(eq=False)
class EncoderBlock(nn.Module):
    dim: int = 64
    num_bands: int = 62
    num_heads: int = 64
    num_kv_heads: int = 8
    dim_head: int = 64

    def __post_init__(self):
        super().__init__()

        self.self_attn = SelfAttention(
            dim=self.dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            dim_head=self.dim_head,
        )

        self.dsblock = ConvBlock(
            1,
            self.dim,
            self.dim,
            kernel_size=2,
            stride=2,
            padding=0
        )

        self.cross_attn = CrossAttention(
            dim=self.dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            dim_head=self.dim_head,
        )

        self.convblock = ConvBlock(
            1,
            self.dim,
            self.dim,
            5
        )

    def forward(self, x_1: Tensor, x_2: Tensor):
        # x_1: (b t_1 k_1 d_1)
        # t_1 > t_2
        t_1, k_1 = x_1.size(1), x_1.size(2)
        t_2, k_2 = x_2.size(1), x_2.size(2)

        kv = rearrange(x_1, "b t k d -> (b t) k d")
        kv = self.self_attn.forward(x=kv)
        kv = rearrange(kv, "(b t) k d -> (b k) d t", t=t_1)
        if t_1 % 2 != 0:
            kv = nn.functional.pad(kv, (0, 1))
        kv = self.dsblock(kv) # (b k) d t_2
        kv = rearrange(kv, "(b k) d t -> (b t) k d", k=k_1)

        q = rearrange(x_2, "b t k d -> (b t) k d")
        x = self.cross_attn.forward(q, kv, kv) # (b t) k d
        x = rearrange(x, "(b t) k d -> (b k) d t", t=t_2)
        x = x + self.convblock(x)
        x = rearrange(x, "(b k) d t -> b t k d", k=k_2)

        return x #, rearrange(kv, "(b t) k d -> b t k d", t=t_2)


@dataclass(eq=False)
class DecoderBlock(nn.Module):
    dim: int = 64
    num_bands: int = 62
    num_heads: int = 64
    num_kv_heads: int = 8
    dim_head: int = 64

    def __post_init__(self):
        super().__init__()

        self.self_attn = SelfAttention(
            dim=self.dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            dim_head=self.dim_head,
        )

        self.usblock = ConvTransposeBlock(
            1,
            self.dim,
            self.dim,
            kernel_size=2,
            stride=2,
            padding=0
        )

        self.cross_attn = CrossAttention(
            dim=self.dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            dim_head=self.dim_head,
        )

        self.convblock = ConvBlock(
            1,
            self.dim,
            self.dim,
            5
        )

    def forward(self, x_1: Tensor, x_2: Tensor):
        # x_1: (b t_1 k_1 d_1)
        # t_1 < t_2
        t_1, k_1 = x_1.size(1), x_1.size(2)
        t_2, k_2 = x_2.size(1), x_2.size(2)

        kv = rearrange(x_1, "b t k d -> (b t) k d")
        kv = self.self_attn.forward(x=kv)
        kv = rearrange(kv, "(b t) k d -> (b k) d t", t=t_1)
        kv = self.usblock(kv) # (b k) d t_2
        if kv.size(-1) > t_2:
            kv = kv[..., :-1]
        kv = rearrange(kv, "(b k) d t -> (b t) k d", k=k_1)

        q = rearrange(x_2, "b t k d -> (b t) k d")
        x = self.cross_attn.forward(q, kv, kv) # (b t) k d
        x = rearrange(x, "(b t) k d -> (b k) d t", t=t_2)
        x = x + self.convblock(x)
        x = rearrange(x, "(b k) d t -> b t k d", k=k_2)

        return x, rearrange(kv, "(b t) k d -> b t k d", t=t_2)
# EOF