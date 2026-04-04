from typing import Optional

import torch
from torch import nn, Tensor
from torch.nn.utils.parametrizations import weight_norm as WN

from deepaudio.module import ActType, Act, NormType, Norm

from .types import ExpertType
from .registry import ExpertRegistry
from ..deep_embed import DeepEmbed, DeepEmbedConfig


_MIN_DEEPEMBED_DIMS = 64


def _create_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    device: str = None,
    dtype: str = None,
):
    if in_features is None:
        return nn.LazyLinear(
            out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
    return nn.Linear(
        in_features,
        out_features,
        bias=bias,
        device=device,
        dtype=dtype,
    )

def _create_dropout(p: float | None):
    if p is not None:
        return nn.Dropout(p)
    else:
        return nn.Identity()


@ExpertRegistry.register(ExpertType.LINEAR)
class Linear(nn.Linear): ...


@ExpertRegistry.register(ExpertType.LAZY_LINEAR)
class LazyLinear(nn.LazyLinear): ...


@ExpertRegistry.register(ExpertType.FFN)
class FFN(nn.Module):
    _EXPANSION = 4
    """
    This class implements a flexible feed-forward neural network that can be configured
    with various numbers of layers, activation functions, and normalization schemes.
    It's commonly used as the FFN component in transformer architectures or as a
    standalone multi-layer perceptron for classification and regression tasks.

    The network architecture follows the pattern:
    Linear -> Normalization -> Activation -> Linear -> ... -> Linear
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        dim_feedforward: Optional[int] = None,
        num_layers: int = 2,
        norm_type: NormType = None,
        act_type: ActType = ActType.SILU,
        dropout: Optional[float] = None,
        weight_norm: bool = False,
        # Deep Embedding
        deep_embed_config: DeepEmbedConfig = None,
        deep_embed_level: int = 0,
    ):
        if dim_feedforward is None:
            dim_feedforward = 4 * in_features

        super().__init__()

        dims = (
            in_features,
            *((dim_feedforward,) * (num_layers - 1)),
            out_features
        )

        self.deep_embed_config = deep_embed_config
        self.deep_embed_level = deep_embed_level

        layers = []

        for ind, (dim_in, dim_out) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = (ind == (len(dims) - 2))
            linear = _create_linear(
                in_features=dim_in,
                out_features=dim_out,
                bias=False if norm_type is None and not is_last else bias,
            )

            if weight_norm:
                linear = WN(linear)

            if not is_last:
                layer = nn.Sequential(
                    linear,
                    Norm(norm_type, dim_out),
                    Act(act_type),
                    _create_dropout(dropout),
                )
            else:
                layer = linear

            if self.use_deep_embed and ind == deep_embed_level:
                embedding_dim = dim_out // deep_embed_config.num_groups
                embedding_dim = max(embedding_dim, _MIN_DEEPEMBED_DIMS)
                self.deep_embed = DeepEmbed(
                    num_embeddings=deep_embed_config.num_embeddings,
                    embedding_dim=dim_out,
                    num_groups=deep_embed_config.num_groups,
                    padding_idx=deep_embed_config.padding_idx,
                )

            layers.append(layer)

        self.layers = nn.ModuleList(layers)

        self.reset_parameters()

    @property
    def use_deep_embed(self):
        return self.deep_embed_config is not None

    def forward(self, x: Tensor, indices: Tensor = None) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.use_deep_embed and i == self.deep_embed_level:
                x = x * self.deep_embed(indices)
        return x

    @torch.no_grad()
    def reset_parameters(self):
        for name, p in self.layers.named_parameters():
            if not nn.parameter.is_lazy(p):
                if "weight" in name:
                    p.normal_(mean=0.0, std=0.02)
                elif "bias" in name:
                    p.zero_()
# EOF
