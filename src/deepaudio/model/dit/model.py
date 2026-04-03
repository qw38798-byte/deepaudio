"""
Classic DiT (Diffusion Transformer) for Latent Space

Based on: "Scalable Diffusion Models with Transformers" (DiT paper)

Simplified baseline implementation for audio latent space processing with flow matching.
"""

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from einops import rearrange


@dataclass
class Config:
    """Classic DiT configuration for audio latent space."""
    # FSQ related
    num_codebooks: int = 64
    codebook_dim: int = 3

    # Model architecture
    hidden_dim: int = 1024
    num_layers: int = 12
    num_heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.0

    # Conditioning
    condition_dim: int = 768  # T5-base
    max_sequence_length: int = 4096


class ClassicDiT(nn.Module):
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
        self.num_codebooks = config.num_codebooks
        self.codebook_dim = config.codebook_dim
        self.hidden_dim = config.hidden_dim

        # 1. Token embedding (discrete codes → continuous vectors)
        self.token_embedding = nn.Linear(
            config.codebook_dim,
            config.hidden_dim
        )

        # 2. Positional embedding
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, config.max_sequence_length, config.hidden_dim)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # 3. Time embedding (flow matching timestep)
        self.time_embedding = SinusoidalEmbedding(config.hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 4),
            nn.GELU(),
            nn.Linear(config.hidden_dim * 4, config.hidden_dim)
        )

        # 4. Condition embedding (text)
        self.condition_proj = nn.Linear(config.condition_dim, config.hidden_dim)

        # 5. Transformer blocks with adaLN
        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout
            )
            for _ in range(config.num_layers)
        ])

        # 6. Final layer norm
        self.final_layer_norm = nn.LayerNorm(config.hidden_dim)

        # 7. Output projection
        self.output_proj = nn.Linear(config.hidden_dim, config.codebook_dim)

        # 8. Zero initialize output for stable training
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor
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
            max_sequence_length=max_sequence_length
        )
        return cls(config)


class DiTBlock(nn.Module):
    """Classic DiT block with adaLN (Adaptive Layer Normalization)"""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()

        # Adaptive Layer Norm parameters (6个仿射变换参数)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim)
        )

        # Self-attention
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )

        # MLP
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * mlp_ratio, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, seq_len, hidden_dim)
            conditioning: (B, hidden_dim) - combined time + condition
        """
        # 生成6个仿射变换参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(conditioning).chunk(6, dim=1)

        # Self-attention with adaLN
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # MLP with adaLN
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )

        return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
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


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal position/time embedding"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) timestep

        Returns:
            emb: (B, dim)
        """
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)

        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb
# EOF
