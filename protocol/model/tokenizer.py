from typing import Dict, Optional, Tuple

from torch import Tensor

from .model import Model


class Tokenizer(Model):
    num_channels: int
    hidden_size: int
    num_classes: int
    codebook_size: int
    codebook_dim: int
    extra_dims: Tuple[int, ...]

    def forward(self, waveform: Tensor) -> Tuple[Tensor, Tensor]:
        ...

    def decode(self, embedding: Tensor) -> Tensor:
        ...

    def indices_to_embedding(
        self,
        indices: Tensor,
        special_ids_map: Optional[Dict[int, Tensor]] = None,
    ) -> Tensor:
        ...
