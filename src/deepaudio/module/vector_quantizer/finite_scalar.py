from dataclasses import dataclass
from typing import Tuple, Literal, Optional, List

import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.protocol.module.vector_quantizer import EncodeOutput

from ..projector import ExpertType, Projector


@dataclass
class FSQConfig:
    """Finite Scalar Quantization configuration.

    Args:
        input_dim: Input dimension size (formerly hidden_size).
        levels_per_codebook: Quantization levels per dimension. Defaults to power=16 config.
        num_codebooks: Number of parallel codebooks.
        expert_type: Expert type for projector.
    """
    input_dim: int
    levels_per_codebook: Optional[Tuple[int]] = None
    num_codebooks: int = 64
    expert_type: ExpertType = None

    def __post_init__(self):
        if self.levels_per_codebook is None:
            self.levels_per_codebook = default_num_levels_per_codebook(16)

        if self.expert_type is None:
            self.expert_type = ExpertType.LINEAR

        self.expert_type = str(self.expert_type)


class FiniteScalarQuantizer(nn.Module):
    """
    Finite Scalar Quantizer (FSQ) module for vector quantization.

    FSQ discretizes R^d to [0, ..., L-1]^d where `L` is the number of levels per dimension.
    It provides a gradient-friendly quantization approach using tanh bounding and straight-through
    estimation.

    The quantization process:
    1. Projects input to target dimension if needed
    2. Bounds values using tanh to a symmetric interval
    3. Rounds to nearest integer using straight-through estimator
    4. Maps back to original space through inverse projection

    Workflow:
        - Align midpoint: Maps R to symmetric interval around zero
        - Bound: Uses tanh to constrain values to (-w, w) where w = (L-1)/2 * (1-eps)
        - Discretize: Rounds to nearest integer with straight-through gradient

    Example:
        >>> quantizer = FiniteScalarQuantizer(input_dim=512, levels_per_codebook=(8, 8, 8, 5, 5, 5))
        >>> x = torch.randn(32, 512)  # Batch of 32 samples, dim 512
        >>> quantized, indices, codes = quantizer(x)
    """
    eps: float = 1e-3

    def __init__(
        self,
        config: Optional[FSQConfig] = None,
        **projector_kwargs
    ):
        super().__init__()

        if config is None:
            config = FSQConfig()

        self.config = config
        self.levels_per_codebook = config.levels_per_codebook

        # Precompute basis for index calculation (cumulative product of levels)
        self._basis = nn.Buffer(torch.cumprod(
            torch.tensor([1, *self.levels_per_codebook[:-1]]), dim=0,
            dtype=torch.int
        ))

        # Precompute quantization parameters
        self.offset_list = [0 if level % 2 else 0.5 for level in self.levels_per_codebook]
        self._levels = nn.Buffer(torch.tensor(self.levels_per_codebook, dtype=torch.int))
        # (1 - eps) enforces the range to be smaller than (-half_l , half_l)
        # it is for avoiding areas with little gradients
        self._half_levels = nn.Buffer((self._levels - 1) * (1 - self.eps) / 2)
        self._offsets = nn.Buffer(torch.tensor(self.offset_list, dtype=torch.float))
        # use tan to approximate atanh since `offset / half_l` is bigger than 1
        self._shifts = nn.Buffer((self._offsets / self._half_levels).tan())
        self._level_mask = None

        self._input_dim = config.input_dim
        self.num_codebooks = config.num_codebooks

        # Determine if projection is needed
        effect_dim = len(self.levels_per_codebook) * self.num_codebooks
        self.use_project = (self._input_dim != effect_dim)

        if self.use_project:
            self.project_in = Projector.from_kwargs(
                in_features=self._input_dim,
                out_features=effect_dim,
                expert_type=config.expert_type,
                **projector_kwargs
            )
            self.project_out = Projector.from_kwargs(
                in_features=effect_dim,
                out_features=self._input_dim,
                expert_type=config.expert_type,
                **projector_kwargs
            )
        else:
            self.project_in = nn.Identity()
            self.project_out = nn.Identity()

    def forward(self, x: Tensor):
        z_e = self.project_in(x)
        z_e = rearrange(z_e, "... (c d) -> ... c d", c=self.num_codebooks)
        codes = self.latents_to_codes(z_e)
        indices = self.codes_to_indices(codes)  # ..., c
        z_q: Tensor = self.project_codes(codes)  # ... d
        return EncodeOutput(
            quantized_latents=z_q,
            indices=indices,
            codebook_vectors=codes,
            latents=z_e,
        )

    def bound(self, z: Tensor) -> Tensor:
        """
        Map (-inf, inf) to bounded symmetric interval.

        For odd L: maps to (-L//2, L//2)
        For even L: maps to (-(L//2), L//2 - 1)

        Args:
            z (Tensor): Input tensor of shape (..., d)

        Returns:
            Tensor: Bounded tensor of same shape
        """
        return (z + self._shifts).tanh() * self._half_levels - self._offsets

    def round(self, z: Tensor) -> Tensor:
        """
        Round with straight-through gradient estimator.

        Args:
            z (Tensor): Input tensor to round

        Returns:
            Tensor: Rounded tensor with original gradients
        """
        return z + (z.round() - z).detach()

    def latents_to_codes(self, latents: Tensor) -> Tensor:
        """
        Quantize continuous values to discrete levels.

        Args:
            z (Tensor): Input tensor of shape (..., c d)

        Returns:
            Tensor: Quantized tensor in range [-1, 1] of shape (... c d)
        """
        flag = self._is_concatenated(latents)
        if flag:
            latents = rearrange(latents, "... (c d) -> ... c d", c=self.num_codebooks)

        # (-inf, inf) -> bounded interval
        latents = self.bound(latents)
        # Round with straight-through estimator
        quantized = self.round(latents)  # [-L//2, L//2]
        # Normalize to [-1, 1] range
        half_width = self._levels // 2
        codes = quantized / half_width # [-1, 1]

        if flag:
            codes = rearrange(codes, "... c d -> ... (c d)")
        return codes

    def round_to_codes(self, continuous_codes: Tensor) -> Tensor:
        """
        Round continuous values to nearest discrete codebook vectors.

        This method snaps near-quantized continuous values to the exact discrete
        codebook vectors on the quantization grid in [-1, 1].

        Args:
            continuous_codes: Continuous values close to valid codebook vectors in [-1, 1]

        Returns:
            Precise discrete codebook vectors on the quantization grid
        """
        half_width = self._levels // 2
        quantized = (continuous_codes * half_width).round()
        return quantized / half_width

    def codes_to_indices(self, codes: Tensor) -> Tensor:
        half_width = self._levels // 2
        levels = codes * half_width + half_width  # [0, level -1]
        levels = levels.round().long()
        return levels
        # return self.levels_to_indices(levels)

    def indices_to_codes(self, indices: Tensor) -> Tensor:
        levels = self.indices_to_levels(indices)  # (..., num_codebooks, codebook_dim)
        half_width = self._levels // 2
        codes = (levels - half_width) / half_width
        return codes

    def indices_to_levels(self, indices: Tensor) -> Tensor:
        """
        Convert merged indices to per-dimension level indices.

        Args:
            indices (Tensor): (..., num_codebooks)

        Returns:
            Tensor: (..., num_codebooks, codebook_dim) in [0, level-1]
        """
        if self._is_levels(indices):
            return indices
        else:
            indices = indices[..., None]
            return (indices // self._basis) % self._levels

    def levels_to_indices(self, levels: Tensor) -> Tensor:
        """
        Convert per-dimension level indices back to merged indices.

        Args:
            levels (Tensor): (..., num_codebooks, codebook_dim) in [0, level-1]

        Returns:
            Tensor: (..., num_codebooks)
        """
        assert self._is_levels(levels)
        return (levels * self._basis).sum(dim=-1)

    def indices_to_probs(self, indices: Tensor, tau: float = 1.):
        """
        Compute per-dimension soft probabilities over discrete levels from indices.

        Args:
            indices (Tensor): (..., num_codebooks) integer indices.
            tau (float): Temperature for softmax over squared distance.

        Returns:
            probs: (..., num_codebooks, codebook_dim, L)
        """
        level_indices = self.indices_to_levels(indices)  # (..., c, d)
        level = max(self.levels_per_codebook)
        level_values = torch.arange(level, device=level_indices.device)
        dist = (level_indices.unsqueeze(-1) - level_values) ** 2
        probs = torch.softmax(-dist / tau, dim=-1)
        return probs

    @property
    def level_mask(self) -> Tensor:
        if self._level_mask is None:
            levels = self._levels.tolist()
            d = len(levels)
            lmax = max(levels)
            base = torch.zeros((d, lmax), dtype=torch.bool)
            for i, lvl in enumerate(levels):
                base[i, :lvl] = True
            self._level_mask = base
        return self._level_mask

    def logits_to_mask(self, logits: Tensor) -> Tensor:
        """
        Build a validity mask for logits.

        Supports logits shaped as (..., num_codebooks, codebook_dim, Lmax)
        or flattened (..., num_codebooks, codebook_dim * Lmax).
        """
        base = self.level_mask.clone().to(device=logits.device)
        d, lmax = base.shape

        if logits.shape[-2:] == (d, lmax):
            return base.view((1,) * (logits.ndim - 2) + base.shape)

        if logits.shape[-1] == d * lmax:
            flat = base.reshape(-1)
            return flat.view((1,) * (logits.ndim - 1) + (d * lmax,))

        raise ValueError(
            f"Unsupported logits shape {tuple(logits.shape)} for level mask "
            f"(expected (..., {d}, {lmax}) or (..., {d*lmax}))"
        )

    def project_codes(self, codes: Tensor):
        codes = rearrange(codes, "... c d -> ... (c d)")
        return self.project_out(codes)

    @classmethod
    def from_kwargs(
        cls,
        input_dim: int,
        levels_per_codebook: Optional[List[int]] = None,
        num_codebooks: int = 1,
        expert_type: Optional[ExpertType] = ExpertType.LINEAR,
        **projector_kwargs,
    ):
        config = FSQConfig(
            input_dim,
            levels_per_codebook=levels_per_codebook,
            num_codebooks=num_codebooks,
            expert_type=expert_type,
        )
        return cls(config, **projector_kwargs)

    @property
    def input_dim(self) -> int:
        """Input feature dimension."""
        return self._input_dim

    @property
    def codebook_size(self):
        return max(self.levels_per_codebook)

    @property
    def codebook_dim(self) -> int:
        return len(self.levels_per_codebook)

    def _is_levels(self, indices: Tensor):
        return (
            indices.ndim == 4 # B T K C
            and indices.size(-1) == len(self.levels_per_codebook)
            and indices.size(-2) == self.num_codebooks
        )

    def _is_concatenated(self, codes_or_latents: Tensor):
        return codes_or_latents.size(-1) != self.codebook_dim


def default_num_levels_per_codebook(power: Literal[8, 10, 12, 14, 16]) -> Tuple[int, ...]:
    """
    Generate default level configurations for FSQ based on target bitrate.

    Note: Even level causes {1} out of the quantized interval!
    
    For example, level=3 discritizes [-1, 1] into [-1, 0, 1], while level=2 into [-1, 0].

    Args:
        power (Literal[8, 10, 12, 14, 16]): Target bitrate power, determines
            the total number of discrete levels and their distribution.

    Returns:
        Tuple[int, ...]: A tuple of integers representing the number of levels
            for each dimension.

    Raises:
        ValueError: If the specified power is not supported.

    Examples:
        >>> default_num_levels_per_codebook(8)
        (8, 6, 5)  # Total combinations: 8*6*5 = 240 ≈ 2^8
    """
    match power:
        case 8:  # 256 combinations ≈ 2^8
            return (8, 6, 5)
        case 9: # 625 combinations ≈ 2^9
            return (5, 5, 5, 5)
        case 10:  # ~1000 combinations ≈ 2^10
            return (8, 5, 5, 5)
        case 12:  # ~4000 combinations ≈ 2^12
            return (7, 5, 5, 5, 5)
        case 14:  # ~15000 combinations ≈ 2^14
            return (8, 8, 8, 6, 5)
        case 16:  # ~65000 combinations ≈ 2^16
            return (8, 8, 8, 5, 5, 5)
        case _:
            raise ValueError(f"power={power} is not supported")
# EOF
