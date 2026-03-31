from dataclasses import dataclass
from typing import Union, Tuple, List, Optional

import torch
from torch import nn, Tensor
from einops import rearrange

from .vanilla import VectorQuantizer, VQConfig, LossDict


@dataclass
class RVQConfig:
    """Configuration for Residual Vector Quantizer"""
    vq_configs: List[VQConfig]
    dropout: Optional[float] = None

    @classmethod
    def from_kwds(
        cls,
        dim: int,
        num_codebooks: int,
        codebook_size: int,
        codebook_dim: Union[int, List[int]] = None,
        scale_grad_by_freq: bool = False,
        project_type: str = "linear",
        weight_norm: bool = False,
        enable_ema: bool = False,
        decay: float = 0.99,
        dropout: Optional[float] = None,
        project_config: Optional[dict] = None
    ) -> 'RVQConfig':
        """Create RVQConfig with uniform VqType configurations"""
        if codebook_dim is None:
            codebook_dim = dim

        if isinstance(codebook_dim, int):
            codebook_dims = [codebook_dim] * num_codebooks
        else:
            codebook_dims = codebook_dim
            assert len(codebook_dims) == num_codebooks

        vq_configs = [
            VQConfig(
                dim=dim,
                codebook_size=codebook_size,
                codebook_dim=cd,
                scale_grad_by_freq=scale_grad_by_freq,
                project_type=project_type,
                project_config=project_config,
                weight_norm=weight_norm,
                enable_ema=enable_ema,
                decay=decay
            )
            for cd in codebook_dims
        ]

        return cls(vq_configs=vq_configs, dropout=dropout)

    @property
    def num_codebooks(self) -> int:
        return len(self.vq_configs)


class ResidualVectorQuantizer(nn.Module):
    """
    Paper: https://arxiv.org/abs/2107.03312

    RVQ consists of multiple vanilla vector quantizers,
    and it quantizes the continuous representation z in a residual manner,
    i.e., z_q = z_q_1 + z_q_2 + ... + z_q_n.

    Each quantizer can have different configurations (codebook size, dimensions, etc.)
    """

    def __init__(self, config: RVQConfig):
        super().__init__()

        self.config = config
        self.num_codebooks = config.num_codebooks
        self.dropout = config.dropout

        # Create quantizer list directly from VqType configs
        self.quantizer_list: List[VectorQuantizer] = nn.ModuleList([
            VectorQuantizer(vq_config) for vq_config in config.vq_configs
        ])

    def forward(self, z: Tensor, num_quantizers: Optional[int] = None) -> Tuple[Tensor, Tensor, Optional[LossDict]]:
        """
        Forward pass of Residual Vector Quantizer

        Args:
            z (Tensor): Input tensor of shape (..., d)
            num_quantizers (int, optional): Number of quantizers to use. Defaults to all.

        Returns:
            Tuple[Tensor, Tensor, Optional[LossDict]]:
                - z_q: Quantized tensor of shape (..., d)
                - indices: Quantization indices of shape (..., num_quantizers)
                - loss_dict: Loss dictionary (None if all quantizers use EMA)
        """
        extra_shape = z.shape[:-1]
        z = rearrange(z, "... d -> (...) d")
        B, device = z.size(0), z.device

        z_q = torch.zeros_like(z)
        residual = z.clone()
        commitment_loss = torch.zeros(B, device=device)
        codebook_loss = torch.zeros(B, device=device)

        indices_list = []
        has_loss = False  # Track if any quantizer returns loss

        if num_quantizers is None:
            num_quantizers = self.num_codebooks

        # Generate random number of quantizers for dropout during training
        random_num_quantizers = torch.full((B,), num_quantizers, device=device)

        if self.training and self.dropout is not None:
            num_dropout = int(B * self.dropout)
            random_num_quantizers[:num_dropout] = torch.randint(
                1, self.num_codebooks + 1,
                size=(num_dropout,), device=device
            )

        for i, quantizer in enumerate(self.quantizer_list):
            if not self.training and i >= num_quantizers:
                break

            z_q_i, indices_i, loss_dict = quantizer.forward(residual)

            # Create mask to apply quantizer dropout
            mask = (i < random_num_quantizers).float()

            # Apply quantized output with mask
            z_q = z_q + z_q_i * mask.view(-1, *[1] * (z_q_i.ndim - 1))
            residual = residual - z_q_i

            # Accumulate losses with mask (each quantizer may have different EMA settings)
            if loss_dict is not None:
                has_loss = True
                commitment_loss += loss_dict.commitment * mask
                codebook_loss += loss_dict.codebook * mask

            indices_list.append(indices_i)

        # Reshape outputs
        z_q = z_q.view(*extra_shape, -1)
        indices = torch.stack(indices_list, dim=-1).view(*extra_shape, -1)

        # Return loss dict only if at least one quantizer uses non-EMA training
        if has_loss:
            return z_q, indices, LossDict(
                commitment=commitment_loss.mean(),
                codebook=codebook_loss.mean()
            )
        else:
            return z_q, indices, None

    def latents_to_codes(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Convert latents to codes (alias for forward without loss)"""
        z_q, indices, _ = self.forward(x)
        return z_q, indices

    def indices_to_codes(self, indices: Tensor, project: bool = True) -> Tensor:
        """
        Convert indices back to codes

        Args:
            indices (Tensor): Indices tensor of shape (..., num_quantizers)
            project (bool): Whether to apply output projection

        Returns:
            Tensor: Reconstructed codes
        """
        codes_list = []

        for i, quantizer in enumerate(self.quantizer_list):
            if i < indices.shape[-1]:
                codes = quantizer.indices_to_codes(indices[..., i], project=project)
                codes_list.append(codes)

        if project:
            # Sum all codes for final reconstruction
            return sum(codes_list)
        else:
            # Concatenate codes along last dimension
            return torch.cat(codes_list, dim=-1)
# EOF