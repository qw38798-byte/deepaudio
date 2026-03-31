from typing import Any, Optional, Tuple

from torch import Tensor

from deepaudio.protocol.module import Module

from .model import Model


class Encoder(Module):
    is_causal: bool
    use_rope: bool

    def forward(self, hidden_state: Tensor, *args, **kwargs) -> Tuple[Tensor, Any, Any]:
        ...


class Decoder(Module):
    is_causal: bool
    use_rope: bool

    def forward(self, q: Tensor, k: Tensor, v: Tensor, *args, **kwargs) -> Tuple[Tensor, Any, Any]:
        ...


class Transformer(Model):
    encoder: Encoder
    decoder: Decoder
    hidden_size: int
    is_causal: bool

    def forward(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        *,
        attention_mask: Optional[Tensor] = None,
        condition: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        ...
