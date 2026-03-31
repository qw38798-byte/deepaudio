"""
BandSplit and BandConcat Modules for Frequency-Aware Audio Processing

This module provides two complementary components for processing audio in the frequency domain:
1. BandSplit: Splits frequency-domain features into multiple bands for independent processing
2. BandConcat: Recombines band-wise processed features back to the frequency domain

These modules are particularly useful for audio source separation, enhancement, and 
generation tasks where different frequency regions require different processing strategies.
"""

from typing import Tuple
from collections import Counter

import torch
from torch import nn, Tensor
from einops import rearrange  # For tensor reshaping operations

from ..wrapper import group_apply
from ..projector import Projector
from ..act import ActType, Act
from ..norm import NormType, Norm

# Pre-defined bandwidth allocation patterns for common FFT sizes
# These patterns allocate frequency bins to bands with increasing bandwidth at higher frequencies

# For n_fft=512 (257 frequency bins)
FREQS_512 = (
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 bins (low frequencies, fine granularity)
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 bins
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 bins
    3, 3, 3, 3, 3, 3, 3, 3,              # 24 bins (medium frequencies, coarser)
    6, 6, 6, 6, 6, 6, 6, 6,              # 48 bins
    12, 12, 12, 12, 12, 12, 12, 12,      # 96 bins (high frequencies, coarsest)
    26, 27                               # Last two bands for remaining bins
)  # Total: 257 frequency bins

# For n_fft=1024 (513 frequency bins)
FREQS_1024 = (
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 bins
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # 12 bins
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,  # 24 bins
    6, 6, 6, 6, 6, 6, 6, 6,              # 48 bins
    12, 12, 12, 12, 12, 12, 12, 12,      # 96 bins
    24, 24, 24, 24, 24, 24, 24, 24,      # 192 bins
    64, 65                               # Last two bands
)  # Total: 513 frequency bins

# For n_fft=2048 (1025 frequency bins) - DEFAULT
FREQS_2048 = DEFAULT_BANDWIDTH_LIST = (
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,  # 24 bins
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,  # 24 bins
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,  # 48 bins
    12, 12, 12, 12, 12, 12, 12, 12,      # 96 bins
    24, 24, 24, 24, 24, 24, 24, 24,      # 192 bins
    48, 48, 48, 48, 48, 48, 48, 48,      # 384 bins
    128, 129                             # Last two bands
)  # Total: 1025 frequency bins for STFT with n_fft=2048

# For n_fft=4096 (2049 frequency bins)
FREQS_4096 = (
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,  # 48 bins (finer low-frequency resolution)
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,  # 48 bins
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,  # 96 bins
    24, 24, 24, 24, 24, 24, 24, 24,      # 192 bins
    48, 48, 48, 48, 48, 48, 48, 48,      # 384 bins
    96, 96, 96, 96, 96, 96, 96, 96,      # 768 bins
    256, 257                             # Last two bands
)  # Total: 2049 frequency bins


def preset_bandwidth_list(n_fft: int) -> Tuple[int, ...]:
    """
    Get the appropriate bandwidth allocation pattern for a given FFT size.
    
    Args:
        n_fft: FFT size (number of points)
        
    Returns:
        Tuple of integers representing number of frequency bins per band
        
    Raises:
        ValueError: If n_fft is not one of the supported sizes
    """
    match n_fft:
        case 4096:
            return FREQS_4096
        case 2048:
            return FREQS_2048
        case 1024:
            return FREQS_1024
        case 512:
            return FREQS_512
        case _:
            raise ValueError(f"Unsupported n_fft={n_fft}")


class BandSplit(nn.Module):
    """
    Split frequency-domain features into multiple frequency bands.
    
    This module divides the input frequency bins into bands of varying sizes
    (typically smaller bands at low frequencies, larger bands at high frequencies).
    Each band is then independently projected to a common dimension for further processing.
    
    The band allocation follows human auditory perception principles:
    - Fine resolution at low frequencies (important for pitch perception)
    - Coarser resolution at high frequencies (consistent with critical bands)
    
    Args:
        dim: Output dimension for each band after projection
        dim_inputs: Tuple defining how many frequency bins each band contains
        band_norm_type: Normalization type to apply before projection
        shared: Whether to share projection weights across bands of same size
        **projector_kwargs: Additional arguments for the Projector module
    
    Input:
        Tensor of shape (..., num_frequencies)
    
    Output:
        Tensor of shape (..., num_bands, dim)
    """

    def __init__(
        self,
        dim: int,
        dim_inputs: Tuple[int] = DEFAULT_BANDWIDTH_LIST,
        band_norm_type: NormType = NormType.RMS,
        shared: bool = False,
        **projector_kwargs,
    ):
        super().__init__()

        # Total number of input frequency bins
        self.dim_in = sum(dim_inputs)

        # Group identical bandwidths together for efficiency
        # Example: If dim_inputs has many bands of size 2, group them
        freq_counts = Counter(dim_inputs)
        # Sort by bandwidth for consistent processing
        self.freq_counts = [(value, count) for value, count in sorted(freq_counts.items())]
        # Example: [(2, 24), (4, 12), (12, 8), (24, 8), (48, 8), (128, 1), (129, 1)]

        # Calculate total bins for each bandwidth group
        self.split_size = [freq * counts for freq, counts in self.freq_counts]
        # Example: [48, 48, 96, 192, 384, 128, 129]

        # Create projection modules for each bandwidth group
        self.project_list = nn.ModuleList([
            group_apply(
                num_bands,  # Number of bands with this bandwidth
                nn.Sequential(
                    Norm(band_norm_type, bandwidth),  # Band-specific normalization
                    Projector.from_kwargs(  # Project to common dimension
                        in_features=bandwidth,
                        out_features=dim,
                        **projector_kwargs
                    )
                ),
                shared=shared  # Whether to share weights across bands
            )
            for bandwidth, num_bands in self.freq_counts
        ])

    def forward(self, x: Tensor) -> Tensor:
        """
        Split input frequency features into bands and project each band.
        
        Args:
            x: Input tensor of shape (..., num_frequencies)
            
        Returns:
            Tensor of shape (..., num_bands, dim)
        """
        # Split into groups based on bandwidth
        band_list = x.split(self.split_size, dim=-1)

        x_list = []
        for i, x_band in enumerate(band_list):
            # Apply projection (output: ... (n_bands*dim))
            x_band = self.project_list[i](x_band)
            # Reshape to (..., n_bands, dim)
            x_band = rearrange(x_band, "... (n d) -> ... n d", n=self.freq_counts[i][1])
            x_list.append(x_band)

        # Concatenate all bands along the band dimension
        return torch.cat(x_list, dim=-2)


class BandConcat(nn.Module):
    """
    Recombine band-wise processed features back to frequency-domain representation.
    
    This is the inverse operation of BandSplit, taking band-wise features and
    projecting them back to their original frequency resolution.
    
    Args:
        dim: Input dimension for each band before projection
        dim_outputs: Tuple defining how many frequency bins each output band should have
        band_norm_type: Normalization type to apply before projection
        shared: Whether to share projection weights across bands of same size
        **projector_kwargs: Additional arguments for the Projector module
    """

    def __init__(
        self,
        dim: int,
        dim_outputs: Tuple[int, ...] = DEFAULT_BANDWIDTH_LIST,
        band_norm_type: NormType = NormType.RMS,
        shared: bool = False,
        **projector_kwargs
    ):
        super().__init__()

        self.dim = dim
        self.dim_outputs = dim_outputs
        self.band_norm_type = band_norm_type
        self.shared = shared

        # Group identical output bandwidths together
        freq_counts = Counter(self.dim_outputs)
        self.freq_counts = [(value, count) for value, count in sorted(freq_counts.items())]

        # Calculate how many dimensions to split for each bandwidth group
        self.split_size = [count * self.dim for _, count in sorted(freq_counts.items())]

        # Normalization layer applied to the concatenated bands
        self.norm = group_apply(
            len(self.dim_outputs),
            Norm(self.band_norm_type, self.dim),
            shared=self.shared
        )

        # Projection + GLU activation for each bandwidth group
        self.mlp_list = nn.ModuleList([
            group_apply(
                counts,
                nn.Sequential(
                    Projector.from_kwargs(
                        in_features=self.dim,
                        out_features=dim_out * 2,  # *2 for GLU
                        **projector_kwargs
                    ),
                    Act(ActType.GLU, dim=-1)  # Gated Linear Unit for non-linearity
                ),
                shared=self.shared
            )
            for dim_out, counts in self.freq_counts
        ])

    def forward(self, x: Tensor) -> Tensor:
        """
        Recombine band-wise features back to frequency-domain representation.
        
        Args:
            x: Input tensor of shape (..., num_bands, dim)
            
        Returns:
            Tensor of shape (..., num_frequencies)
        """
        # Flatten band dimension: (..., k, dim) -> (..., k*dim)
        x_bands = rearrange(x, "... n d -> ... (n d)")

        # Apply normalization
        x_bands = self.norm(x_bands)

        # Split into groups based on original bandwidth allocation
        x_bands = x_bands.split(self.split_size, dim=-1)

        # Project each group back to frequency bins
        ys = []
        for mlp, x in zip(self.mlp_list, x_bands):
            y = mlp(x)  # Shape: (... n * dim_out)
            ys.append(y)

        # Concatenate all frequency bins
        return torch.cat(ys, dim=-1)
# EOF