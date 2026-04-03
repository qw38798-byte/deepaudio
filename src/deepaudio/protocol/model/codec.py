from dataclasses import dataclass

from torch import Tensor

from deepaudio.protocol.module import VQEncodeOutput, VectorQuantizer

from .model import Model


# Only for capability
@dataclass(eq=False)
class EncodeOutput:
    """Codec encode result with both discrete and continuous representations.

    Shape convention:
        `latents`, `codebook_vectors`, and `quantized_latents` keep their
        feature dimension on the last axis, while the leading axes preserve the
        aligned spatial or temporal structure of the encoded representation.
    """
    quantized_latents: Tensor
    indices: Tensor | None = None
    codebook_vectors: Tensor | None = None
    latents: Tensor | None = None
    length: int | None = None


class Codec(VectorQuantizer, Model):
    num_channels: int
    sample_rate: int
    quantizer: VectorQuantizer

    def encode(self, x: Tensor) -> VQEncodeOutput:
        """
        Encoding batched audio data to latent and indices.

        Args:
            x (Tensor): Input audio waveform, shape `(batch, channels, samples)`.

        Returns:
            EncodeOutput: A dataclass containing the quantized latents (`quantized_latents`),
                codebook indices (`indices`), raw codebook vectors (`codebook_vectors`),
                continuous latents (`latents`), and original length (`length`).
        """
        ...

    def decode(self, quantized_latents: Tensor) -> Tensor:
        """
        Decoding quantized latents back to audio waveform.

        Args:
            quantized_latents (Tensor): Quantized latent representation, typically
                `EncodeOutput.quantized_latents`.
                Shape is `(batch, latent_frames, latent_dim)`.
                Note: `latent_frames` is typically much smaller than the original
                audio samples (e.g., 512x downsampled).

        Returns:
            Tensor: Reconstructed audio waveform, shape `(batch, channels, samples)`.
        """
        ...

    def project_codes(self, codebook_vectors: Tensor) -> Tensor:
        """
        Projects raw codebook vectors into the final latent space expected by the decoder.

        This is a critical step that transforms the discrete codebook representations
        into a continuous, potentially more expressive, space for decoding.

        Mathematical Relationship:
            For a typical forward pass:
            `encode(x).quantized_latents == project_codes(encode(x).codebook_vectors)`

        Args:
            codebook_vectors (Tensor): Raw vectors fetched from the codebook(s).
                Shape: `(..., total_codebook_dim)`, where `total_codebook_dim` is usually
                `num_codebooks * codebook_dim_per_book`.

        Returns:
            Tensor: Projected latent representation, shape `(..., latent_dim)`.
                This `latent_dim` may differ from `total_codebook_dim`.
        """
        ...

    def latents_to_codes(self, latents: Tensor) -> Tensor:
        """
        Converts continuous latent representations directly to discrete codebook vectors.

        This is the **"hard" quantization forward pass**, mapping unquantized latents to
        the nearest codebook entries. It is used during training to compute quantization
        losses and during inference for analysis.

        Workflow:
            `continuous_latent -> (quantize) -> codebook_vectors`

        Args:
            latents (Tensor): Continuous (unquantized) latent representations.
                Shape: `(..., codebook_dim)`.

        Returns:
            Tensor: Corresponding codebook vectors, shape `(..., codebook_dim)`.
        """
        ...

    def indices_to_codes(self, indices: Tensor) -> Tensor:
        """
        Maps codebook indices back to their corresponding codebook vectors.

        This is the lookup step in the decoding pipeline, reversing the quantization.
        It is typically called internally by `decode` after entropy decoding or when
        reconstructing from stored indices.

        Workflow:
            `indices -> (lookup) -> codebook_vectors -> (project) -> quantized_latents -> (decode) -> audio`

        Args:
            indices (Tensor): Codebook indices. Shape: `(..., num_codebooks)`.
                Each index should be in `[0, codebook_size - 1]`.

        Returns:
            Tensor: Fetched codebook vectors, shape `(..., num_codebooks, codebook_dim_per_book)`.
        """
        ...

    def indices_to_probs(self, indices: Tensor, tau: float = 1.) -> Tensor:
        """
        Convert flat indices to per-dimension soft probabilities.
        """
        ...

    def logits_to_mask(self, logits: Tensor) -> Tensor:
        """
        Build a validity mask for logits.
        """
        ...

    # Note: A `forward` method (e.g., performing encode -> quantize -> decode) is not
    # mandated by this protocol. While common in end-to-end training, its exact
    # signature (e.g., whether to return loss, EncodeOutput, or just audio) can vary
    # greatly between implementations. Implementers are free to add it as needed.
# EOF
