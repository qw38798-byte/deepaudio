from dataclasses import dataclass
from typing import Protocol, Optional, Tuple

from torch import Tensor


@dataclass(eq=False)
class EncodeOutput:
    """
    Container for all outputs from the audio encoder's `encode` method.

    Args:
        z (Tensor): **Quantized and (usually) projected latent representation**.
            Shape: `(batch, time, dimension)`. This is typically the input to `decode`.
        indices (Tensor, optional): **Indices into the codebook(s)**.
            Shape: `(batch, time, num_codebooks)`. Required for training or entropy coding.
        codes (Tensor, optional): **Raw vectors from the codebook(s) before any projection**.
            Shape: `(batch, time, num_codebooks, latent_dim)`. Useful for analysis or specific loss calculations.
        latents (Tensor, optional): **Unquantized/continuous latent representation**.
            Shape: `(batch, time, num_codebooks, latent_dim)`. May have a different dimension than `z`.
        length (int, optional): **Original temporal length of the input audio** (in samples).
            Important if the encode/decode process changes the number of timesteps.
    """
    z: Tensor
    indices: Tensor
    codes: Optional[Tensor] = None
    latents: Optional[Tensor] = None
    length: Optional[int] = None


class VectorQuantizer(Protocol):
    num_codebooks: Optional[int]
    codebook_size: Optional[int]
    codebook_dim: Optional[int]
    hidden_size: Optional[int]

    def latents_to_codes(self, x: Tensor) -> Tensor:
        """
        Quantize continuous values to discrete values.

        Args:
            z (Tensor): Input tensor of shape (..., d)

        Returns:
            Tensor: Quantized tensor of shape (... d)
        """
        ...

    def codes_to_indices(self, codes: Tensor) -> Tensor:
        """
        Convert quantized codes to flat indices.

        Args:
            codes (Tensor): Quantized codes of shape (..., num_codebooks, codebook_dim)

        Returns:
            Tensor: Flat indices of shape (..., num_codebooks)
        """
        ...

    def indices_to_codes(self, indices: Tensor) -> Tensor:
        """
        Convert flat indices back to quantized codes.

        Args:
            indices (Tensor): Flat indices of shape (..., num_codebooks)

        Returns:
            Tensor: Reconstructed tensor of shape (..., num_codebooks, codebook_dim)
        """
        ...

    def indices_to_probs(self, indices: Tensor) -> Tuple[Tensor, Tensor]: ...

    def round_to_codes(self, continuous_codes: Tensor) -> Tensor:
        """
        Round continuous values to nearest discrete codebook vectors.

        Args:
            continuous_codes (Tensor): Continuous values close to valid codebook vectors.

        Returns:
            Tensor: Precise discrete codebook vectors on the quantization grid
        """
        ...

    def project_codes(self, codes: Tensor) -> Tensor:
        """
        Project quantized codes to original space

        Args:
            codes (Tensor): (..., num_codebooks, codebook_dim)

        Returns:
            Tensor: (..., dim)
        """
        ...
# EOF