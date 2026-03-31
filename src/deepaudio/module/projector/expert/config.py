from typing import Optional, Tuple
from dataclasses import dataclass, field

import torch
from torch import Tensor

from deepaudio.module import ActType, NormType


@dataclass
class LinearConfig:
    in_features: int
    out_features: int
    bias: bool = True


@dataclass
class FFNConfig:
    """ Feed-Forward Network (FFN), also known as Multi-Layer Perceptron (MLP).

    Args:
        in_features (int): The number of input features.
            Must match the last dimension of input tensors passed to forward().
        out_features (int): The number of output features.
            Determines the last dimension of the output tensor.
        dim_feedforward (int): The number of features in the hidden layers.
            If None, it is set to 4 * in_features (following transformer conventions).
        num_layers (int): The number of layers in the network.
            Must be at least 2. Defaults to 2 (single hidden layer).
        norm_type (NormType): The type of normalization. Defaults to None.
        act_type (ActType): The type of activation function. Defaults to ActType.GELU.
    """
    in_features: int
    out_features: int
    bias: bool = True
    dim_feedforward: Optional[int] = None
    num_layers: int = 2
    norm_type: NormType = None
    act_type: ActType = ActType.GELU
    dropout: Optional[float] = None

    weight_norm: bool = False

    def __post_init__(self):
        if self.dim_feedforward is None:
            self.dim_feedforward = 4 * self.in_features

        self.norm_type = str(self.norm_type)
        self.act_type = str(self.act_type)


@dataclass
class KANConfig:
    in_features: int
    out_features: int
    grid_size: int = 5
    spline_order: int = 3
    scale_noise: float = 0.1
    scale_base: float = 1.0
    scale_spline: float = 1.0
    enable_standalone_scale_spline: bool = True
    grid_eps: float = 0.02
    grid_range: Tuple[int, int] = (-1, 1)
    act_type: ActType = ActType.SILU
    h: Optional[int] = field(init=False, default=None)
    grid: Optional[Tensor] = field(init=False, default=None)
    def __post_init__(self):
        self.h = (self.grid_range[1] - self.grid_range[0]) / self.grid_size
        self.grid = (
            torch.arange(
                -self.spline_order, self.grid_size + self.spline_order + 1
            ) * self.h + self.grid_range[0]
        ).expand(self.in_features, -1).contiguous()

        self.act_type = str(self.act_type)


ExpertConfig = LinearConfig | FFNConfig | KANConfig
# EOF