from typing import Optional
from dataclasses import dataclass, replace

from torch import nn
from einops.layers.torch import Rearrange

from .dynamic import DynamicConv, DynamicConvTranspose, RouterConfig
from ..utils import ConvConfig, ConvTransposeConfig, conv_nd, conv_transpose_nd

from ...norm import NormType, Norm
from ...act import ActType, Act


@dataclass
class BlockConfig:
    """
    Configuration for neural network block components and execution order.

    Controls normalization, activation, and weight normalization settings
    for convolutional blocks.

    Args:
        norm_type (NormType): Normalization type. Default: GROUP.
        act_type (ActType): Activation function type. Default: RELU.
        pre_norm (bool): If True, normalize before operations. Default: True.
        weight_norm (bool): Apply weight normalization. Default: False.
        spectral_norm (bool): Apply spectral normalization. Default: False.

    Note:
        weight_norm and spectral_norm cannot be used simultaneously.
    """
    norm_type: NormType = NormType.GROUP
    act_type: ActType = ActType.RELU
    pre_norm: bool = True
    weight_norm: bool = False
    spectral_norm: bool = False

    def __post_init__(self):
        #! For Safe Serialization
        self.norm_type = str(self.norm_type)
        self.act_type = str(self.act_type)


def _apply_norm(
    module: nn.Module,
    dim: int = 0,
    weight_norm: bool = False,
    spectral_norm: bool = False
):
    assert sum([weight_norm, spectral_norm]) <= 1

    if weight_norm:
        module = nn.utils.parametrizations.weight_norm(module, dim=dim)
    elif spectral_norm:
        module = nn.utils.parametrizations.spectral_norm(module, dim=dim)

    return module


def _norm(norm_type: NormType, channels: int, groups: int):
    # Create normalization layer with special handling for RMSNorm
    if norm_type == NormType.RMS:
        # RMSNorm requires channel-last format, so we rearrange
        norm = nn.Sequential(
            Rearrange(pattern="b c ... -> b ... c"),  # Channel-last
            nn.RMSNorm(channels),
            Rearrange(pattern="b ... c -> b c ...")   # Channel-first
        )
    else:
        # Standard normalization layers (BatchNorm, GroupNorm, etc.)
        norm = Norm(norm_type, channels, num_groups=groups)
    return norm


def _act(act_type: ActType, channels: int):
    # Create activation layer with appropriate parameters
    # dim=1 specifies channel dimension for activations that need it (e.g., PReLU)
    act = Act(act_type, dim=1, channels=channels)
    return act


def _conv(
    conv_config: ConvConfig,
    router_config: Optional[RouterConfig],
    weight_norm: bool,
    spectral_norm: bool
):
    if router_config is None:
        conv = conv_nd(conv_config)
    else:
        conv = DynamicConv(conv_config, router_config)
    return _apply_norm(conv, dim=0, weight_norm=weight_norm, spectral_norm=spectral_norm)


def _conv_transpose(
    conv_config: ConvTransposeConfig,
    router_config: Optional[RouterConfig],
    weight_norm: bool,
    spectral_norm: bool
):
    if router_config is None:
        conv = conv_transpose_nd(conv_config)
    else:
        conv = DynamicConvTranspose(conv_config, router_config)
    return _apply_norm(conv, dim=1, weight_norm=weight_norm, spectral_norm=spectral_norm)


def _sequential(
    conv_config: ConvConfig | ConvTransposeConfig,
    router_config: Optional[RouterConfig],
    block_config: Optional[BlockConfig],
    transposed: bool,
):
    norm_type = block_config.norm_type
    act_type = block_config.act_type
    pre_norm = block_config.pre_norm
    weight_norm = block_config.weight_norm
    spectral_norm = block_config.spectral_norm

    if transposed:
        _conv_func = _conv_transpose
    else:
        _conv_func = _conv

    if pre_norm:
        in_channels = conv_config.in_channels
        norm = _norm(
            norm_type,
            in_channels,
            conv_config.groups
        )
        act = _act(act_type, in_channels)
        in_channels = Act.channels_after(act_type, in_channels)

        conv = _conv_func(
            replace(conv_config, in_channels=in_channels),
            router_config, weight_norm, spectral_norm
        )

        return [norm, act, conv]

    else:
        out_channels = conv_config.out_channels
        out_channels = Act.channels_before(act_type, out_channels)
        conv = _conv_func(
            replace(conv_config, out_channels=out_channels),
            router_config, weight_norm, spectral_norm
        )

        norm = _norm(
            norm_type,
            out_channels,
            conv_config.groups
        )
        act = _act(act_type, out_channels)

        return [conv, norm, act]


class ConvBlock(nn.Sequential):
    """
    Configurable convolutional block with normalization, activation, and optional dynamic convolution.

    Args:
        conv_config: Convolution parameters (channels, kernel, stride, etc.)
        router_config: Optional dynamic convolution configuration
        block_config: Operation order and types (norm, activation, etc.)
    """
    def __init__(
        self,
        conv_config: ConvConfig,
        router_config: Optional[RouterConfig] = None,
        block_config: Optional[BlockConfig] = None,
    ):
        block_config = block_config or BlockConfig()
        super().__init__(*_sequential(conv_config, router_config, block_config, False))


class ConvTransposeBlock(nn.Sequential):
    """
    Configurable convolutional block with normalization, activation, and optional dynamic convolution.

    Args:
        conv_config: Convolution parameters (channels, kernel, stride, etc.)
        router_config: Optional dynamic convolution configuration
        block_config: Operation order and types (norm, activation, etc.)
    """
    def __init__(
        self,
        conv_config: ConvTransposeConfig,
        router_config: RouterConfig = None,
        block_config: BlockConfig = None,
    ):
        block_config = block_config or BlockConfig()
        super().__init__(*_sequential(conv_config, router_config, block_config, True))
# EOF