"""
DiT (Diffusion Transformer) for Latent Space

Based on: "Scalable Diffusion Models with Transformers" (DiT paper)

Simplified baseline implementation for audio latent space processing with flow matching.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn, Tensor
from einops import rearrange

from .module import BlockConfig, AdaBlock


@dataclass
class Config:
    num_layers: int
    modulation_type: str = "ada_norm"
    block_config: BlockConfig


class DiT(nn.Module):
    """
    Classic DiT for Latent Space Diffusion/Flow Matching

    Simplified baseline for audio latent space processing.
    Uses adaLN (Adaptive Layer Normalization) for condition injection.
    """
    def __init__(
        self,
        config: Config
    ):
        super().__init__()

        self.config = config

        self.cond_proj = nn.LazyLinear(config.block_config.hidden_size)


    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        *,

    ) -> torch.Tensor:
        """
        Predict velocity/noise at timestep t.

        Args:
            x: Noisy latent codes at timestep t, shape (B, T, num_codebooks, codebook_dim)
            t: Timestep, shape (B,)
            condition: Text conditioning, shape (B, condition_dim) or (B, seq_len, condition_dim)

        Returns:
            Predicted clean latent codes, shape (B, T, num_codebooks, codebook_dim)
        """
        B, T, num_codebooks, codebook_dim = x.shape

        # 1. Flatten and reshape
        x = rearrange(x, 'b t c d -> b (t c) d')  # (B, T*C, D)

        # 2. Token embedding
        x = self.token_embedding(x)  # (B, T*C, hidden_dim)

        # 3. Add positional embedding
        seq_len = x.shape[1]
        x = x + self.pos_embedding[:, :seq_len, :]

        # 4. Time embedding
        t_emb = self.time_embedding(t)  # (B, hidden_dim)
        t_emb = self.time_mlp(t_emb)    # (B, hidden_dim)

        # 5. Condition embedding
        if condition.dim() == 2:
            # Global condition (B, condition_dim)
            c_emb = self.condition_proj(condition)  # (B, hidden_dim)
        else:
            # Sequence condition (B, seq_len, condition_dim)
            c_emb = condition.mean(dim=1)  # Pool to (B, condition_dim)
            c_emb = self.condition_proj(c_emb)

        # 6. Combine time and condition
        conditioning = t_emb + c_emb  # (B, hidden_dim)

        # 7. Transformer blocks with adaLN
        for block in self.blocks:
            x = block(x, conditioning)

        # 8. Final layer norm
        x = self.final_layer_norm(x)

        # 9. Output projection
        x = self.output_proj(x)  # (B, T*C, codebook_dim)

        # 10. Reshape back
        x = rearrange(x, 'b (t c) d -> b t c d', t=T, c=num_codebooks)

        return x

    @classmethod
    def from_kwargs(
        cls,
        num_codebooks: int = 64,
        codebook_dim: int = 3,
        hidden_dim: int = 1024,
        num_layers: int = 12,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        condition_dim: int = 768,
        max_sequence_length: int = 4096,
        use_mhc: bool = False,
        mhc_expansion_rate: int = 4,
        mhc_dynamic: bool = False,
    ):
        config = Config(
            num_codebooks=num_codebooks,
            codebook_dim=codebook_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            condition_dim=condition_dim,
            max_sequence_length=max_sequence_length,
            use_mhc=use_mhc,
            mhc_expansion_rate=mhc_expansion_rate,
            mhc_dynamic=mhc_dynamic
        )
        return cls(config)
# EOF
