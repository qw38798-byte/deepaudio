from dataclasses import dataclass
from typing import Protocol, Optional, Tuple

from torch import Tensor


# Workflow
# -> input
# latents = in_proj(input)
# codebook_vectors = latents_to_codes(latents)
# indices = codes_to_indices(codebook_vectors)
# quantized_latents = project_codes(codebook_vectors)


@dataclass(eq=False)
class EncodeOutput:
    """Standard output of a vector quantization encode step.

    `quantized_latents` is the final latent representation after optional code
    projection, while `codebook_vectors` stores the raw vectors selected from the
    codebook before projection.

    Shape convention:
        All latent-like tensors keep their feature dimension on the last axis.
        Any leading axes are treated as aligned spatial or temporal dimensions.
        In other words, `latents`, `codebook_vectors`, and `quantized_latents`
        should share the same non-feature layout.
    """
    quantized_latents: Tensor
    indices: Tensor
    codebook_vectors: Optional[Tensor] = None
    latents: Optional[Tensor] = None
    length: Optional[int] = None


class VectorQuantizer(Protocol):
    """Minimal protocol shared by codec-style vector quantizers.

    The common workflow is:
        latents -> codebook_vectors -> indices
        codebook_vectors -> quantized_latents

    Shape convention:
        Feature channels stay on the last dimension for latent-like tensors.
        Spatial or temporal axes should be preserved and aligned across the
        quantization workflow.
    """
    num_codebooks: Optional[int]
    codebook_size: Optional[int]
    codebook_dim: Optional[int]
    hidden_size: Optional[int]

    # For workflow
    def latents_to_codes(self, latents: Tensor) -> Tensor: ...
    def codes_to_indices(self, codebook_vectors: Tensor) -> Tensor: ...
    def indices_to_codes(self, indices: Tensor) -> Tensor: ...
    def project_codes(self, codebook_vectors: Tensor) -> Tensor: ...

    # For smooth labeling
    def indices_to_probs(self, indices: Tensor) -> Tuple[Tensor, Tensor]: ...


class FiniteScalarQuantizer(VectorQuantizer):
    """Vector quantizer protocol extended with FSQ-specific level operations."""
    num_levels_per_codebook: Optional[Tuple[int]]
    def unscaled_codes_to_codes(self, unscaled_codes: Tensor) -> Tensor: ...
    def indices_to_levels(self, indices: Tensor) -> Tensor: ...
    def levels_to_indices(self, levels: Tensor) -> Tensor: ...
