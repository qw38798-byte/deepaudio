from dataclasses import dataclass
from typing import Protocol, Optional, Tuple

from torch import Tensor


@dataclass(eq=False)
class EncodeOutput:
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
    level_list: Optional[Tuple[int]]

    def latents_to_codes(self, x: Tensor) -> Tensor: ...
    def codes_to_indices(self, codes: Tensor) -> Tensor: ...
    def indices_to_codes(self, indices: Tensor) -> Tensor: ...
    def indices_to_probs(self, indices: Tensor) -> Tuple[Tensor, Tensor]: ...
    def snap_codes(self, codes: Tensor) -> Tensor: ...
    def project_codes(self, codes: Tensor) -> Tensor: ...
    def indices_to_levels(self, indices: Tensor) -> Tensor: ...
    def levels_to_indices(self, levels: Tensor) -> Tensor: ...
