from dataclasses import dataclass
from typing import Optional, Callable, Literal, Tuple, Union
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from einops import rearrange

from deepaudio.utils.helper import broadcast_with

from ..utils import ConvConfig, ConvTransposeConfig, conv_nd
from ..eca import eca_kernel_size
from ...wrapper import adaptive_avg_pool_nd, adaptive_max_pool_nd
from ...act import ActType, Act


@dataclass
class DynamicConfig:
    """
    Configuration for dynamic computation.

    Args:
        num_experts (int): Number of expert convolution kernels to use
        strategy (str): Routing strategy, either "softmax" or "sigmoid"
        temperature (float): Temperature parameter for softmax routing
        dirichlet_strategy (str): Strategy to calculate dirichlet temperature
        betas (Tuple[float, float]): EMA hyperparameters, default: (0.9, 0.9)
    """
    num_experts: int = 4
    strategy: Literal["softmax", "sigmoid"] = "softmax"
    temperature: Union[float, Literal["off", "dirichlet"]] = "off"
    dirichlet_strategy: Literal["var", "std", "range"] = "std"
    betas: Tuple[float, float] = (0.9, 0.9)

    def __post_init__(self):
        if isinstance(self.temperature, float):
            assert self.temperature > 0


def _base_weight_fn(strategy: str, temperature: float = None):
    match strategy:
        case "sigmoid":
            base_fn = torch.sigmoid
        case "softmax":
            def weight_fn(x: Tensor):
                if isinstance(temperature, float):
                    x = x / temperature
                return x.softmax(dim=-1)
            base_fn = weight_fn
        case _:
            raise ValueError
    return base_fn


def _dirichlet_temperature(strategy: str, alpha: Tensor):
    match strategy:
        case "var":
            return alpha.var()
        case "std":
            return alpha.std()
        case "range":
            return alpha.max() - alpha.min()
        case _:
            raise ValueError


class DynamicMixin:
    _expert_means: Tensor
    _expert_means_square: Tensor
    _betas: Tuple[float, float] = (0.9, 0.9) #

    #: Callable[[Tensor], Tensor]: Function to compute expert weights from logits
    _expert_weight_fn: Callable[[Tensor], Tensor]

    _eps: float = 1e-6

    def setup_dynamic_config(self, config: DynamicConfig):
        """
        Setup experts statistics and weight function based on configuration.

        Args:
            config (DynamicConfig): _description_

        Returns:
            _type_: _description_
        """
        self._expert_means = nn.Buffer(torch.ones(config.num_experts) / config.num_experts)
        self._expert_means_square = nn.Buffer((torch.ones(config.num_experts) / config.num_experts))

        # (b c ...)
        base_fn = _base_weight_fn(config.strategy, config.temperature)

        if config.temperature == "dirichlet":
            def _expert_weight_fn(x: Tensor):
                temperature = _dirichlet_temperature(config.dirichlet_strategy, self.alpha)
                temperature = 1 + temperature.clamp_min(self._eps).log()
                return base_fn(x / temperature)
            self._expert_weight_fn = _expert_weight_fn

        else:
            self._expert_weight_fn = base_fn

        self._betas = config.betas

    @torch.no_grad()
    def update_dynamics(self, attn: Tensor):
        """
        Update dynamics given current attention weights

        Args:
            attn (Tensor): (b, e)
        """
        mean_activs = attn.mean(dim=0)
        self._expert_means = ema_update(self._expert_means, mean_activs, decay=self._betas[0])
        self._expert_means_square = ema_update(self._expert_means_square, (attn ** 2).mean(), decay=self._betas[1])

    @property
    def expert_weight_fn(self):
        """ Calculate expert weights from logits
        """
        return self._expert_weight_fn

    @property
    def expert_means(self):
        return self._expert_means

    @property
    def expert_vars(self):
        with torch.no_grad():
            return self._expert_means_square - self._expert_means ** 2

    @property
    def alpha(self):
        mean = self.expert_means
        var = self.expert_vars
        return  mean * (1 - mean) / (var + 1e-6) - 1

    @property
    def monitor(self):
        with torch.no_grad():
            return {
                "expert_means": self.expert_means,
                "expert_vars": self.expert_vars,
                "alpha": self.alpha,
                "temperature": 1 + _dirichlet_temperature("std", self.alpha).clamp_min(self._eps).log()
            }


@dataclass
class RouterConfig(DynamicConfig):
    """
    Configuration for the dynamic router.

    This class extends DynamicConfig with router-specific parameters.
    All parameters from DynamicConfig are also available.

    Router-specific args:
        reduction (int): Channel reduction factor for the router network
        pool_size (int | None): Size for optional input pooling/slicing
        pool_mode (str): Pooling mode, either "avg" or "max", default: "avg"
        act_type (ActType): Activation function for the router network
    """
    reduction: Optional[int] = None
    pool_size: Optional[int] = None
    pool_mode: Literal["avg", "max"] = "avg"
    act_type: ActType = ActType.RELU

    def __post_init__(self):
        self.act_type = str(self.act_type)


def _create_router(conv_config: ConvConfig, router_config: RouterConfig):
    # Router network: generates attention weights for expert selection based on input features.
    if router_config.reduction is None:
        conv = nn.Sequential(
            conv_nd(ConvConfig(
                dims=conv_config.dims,
                in_channels=conv_config.in_channels,
                out_channels=conv_config.in_channels,
                kernel_size=eca_kernel_size(conv_config.in_channels),
            )),
            Act(router_config.act_type, channels=conv_config.in_channels),
        )
        hidden_size = conv_config.in_channels
    else:
        # Architecture: conv_nd -> Activation -> conv_nd -> Activation
        hidden_size = conv_config.in_channels // router_config.reduction
        conv = nn.Sequential(
        # First convolution block to reduce channels for routing computation
            conv_nd(ConvConfig(
                dims=conv_config.dims,
                in_channels=conv_config.in_channels,
                out_channels=hidden_size,
                kernel_size=3,
            )),
            Act(router_config.act_type, channels=hidden_size),
            # Second convolution block for further processing
            conv_nd(ConvConfig(
                dims=conv_config.dims,
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=3,
            )),
            Act(router_config.act_type, channels=hidden_size),
        )

    # Select pooling function based on pool_mode
    match router_config.pool_mode:
        case "avg":
            _create_pool = adaptive_avg_pool_nd
        case "max":
            _create_pool = adaptive_max_pool_nd
        case _:
            raise ValueError

    return nn.Sequential(
        conv,
        # Global spatial pooling to aggregate spatial information into a channel descriptor
        _create_pool(conv_config.dims, 1),
        # Final 1x1 convolution to produce expert attention weights (one per expert)
        conv_nd(ConvConfig(
            dims=conv_config.dims,
            in_channels=hidden_size,
            out_channels=router_config.num_experts,
            kernel_size=1
        ))
    )


def _valid_dynamic_conv_1d(conv_config: ConvConfig, router_config: RouterConfig):
    kernel_size, stride, padding, dilation = (
        conv_config.kernel_size[0], conv_config.stride[0],
        conv_config.padding[0], conv_config.dilation[0]
    )

    assert dilation % 2 == 1

    kernel_size = 1 + (kernel_size - 1) * dilation
    message = f"kernel_size={kernel_size}, stride={stride}, " \
                f"padding={padding}, pool_size={router_config.pool_size}"

    if kernel_size % 2 == 0:
        assert stride == kernel_size // 2 and padding == stride // 2, message
        if router_config.pool_size is not None:
            assert router_config.pool_size % kernel_size == 0, message
    else:
        assert stride == 1 and padding == (kernel_size - 1) // 2, message


def _valid_dynamic_conv(conv_config: ConvConfig, router_config: RouterConfig):
    match conv_config.dims:
        case 1:
            _valid_dynamic_conv_1d(conv_config, router_config)
        case _:
            ...


def _fallback(x: Tensor, router_config: RouterConfig):
    if router_config.pool_size is None:
        return True
    elif x.ndim == 3 and x.size(-1) < router_config.pool_size:
        return True
    return False


class DynamicConv(nn.Module, DynamicMixin):
    """
    Dynamic Convolution Module

    This module implements dynamic convolution where the convolution weights are
    dynamically generated based on input features. It uses multiple expert kernels
    and adaptively combines them using attention weights computed from the input.
    """
    def __init__(
        self,
        conv_config: ConvConfig,
        router_config: Optional[RouterConfig] = None
    ):
        """
        Initialize the dynamic convolution module after dataclass initialization.
        Sets up the router network, expert weights, and convolution function.
        """
        super().__init__()

        if router_config is None:
            router_config = RouterConfig()

        _valid_dynamic_conv(conv_config, router_config)

        self.conv_config = conv_config
        self.router_config = router_config

        self.setup_dynamic_config(router_config)

        self.router = _create_router(conv_config, router_config)

        # Expert weights: multiple convolution kernels
        # Shape: (num_experts, out_channels, in_channels//groups, *kernel_size)
        self.weight = nn.Parameter(torch.empty(
            router_config.num_experts,
            conv_config.out_channels,
            conv_config.in_channels // conv_config.groups,
            *conv_config.kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if conv_config.bias:
            self.bias = nn.Parameter(torch.empty(router_config.num_experts, conv_config.out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        # Select appropriate convolution function based on dimensionality
        match conv_config.dims:
            case 1:
                self._conv_fn = nn.functional.conv1d
            case 2:
                self._conv_fn = nn.functional.conv2d
            case 3:
                self._conv_fn = nn.functional.conv3d
            case _:
                raise ValueError("Unsupported dimensionality")

        self.reset_parameters()

    @property
    def num_experts(self):
        return self.num_experts

    def reset_parameters(self):
        """
        Initialize parameters with appropriate methods.
        Uses Kaiming normal initialization for weights and zeros for biases.
        """
        # Initialize weights for each expert using Kaiming normal initialization
        for i in range(self.router_config.num_experts):
            nn.init.kaiming_normal_(
                self.weight[i],
                mode='fan_out',
                nonlinearity=self.router_config.act_type
            )

        # Initialize bias to zeros
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor):
        """
        Forward pass of the dynamic convolution.

        Args:
            x (Tensor): Input tensor of shape (batch, channels, *spatial_dims)

        Returns:
            Tensor: Output tensor after dynamic convolution
        """
        if _fallback(x, self.router_config):
            padding = self.conv_config.padding
        # Optional input slicing for memory efficiency (currently only for 1D)
        else:
            assert self.conv_config.dims == 1, "Slicing currently only supported for 1D convolution"
            # Slice input into chunks of pool_size for processing
            x_slice, output_length = self._slice_1d(x, self.router_config.pool_size)  # Shape: (b, c, k, t')
            K = x_slice.size(-2)  # Number of slices
            # Reshape to process each slice independently
            x = rearrange(x_slice, "b c k t -> (b k) c t")
            # _slice already pad x
            padding = 0

        # Generate attention weights using the router network
        logits: Tensor = self.router.forward(x) # Shape: (b, num_experts, 1, ...)
        logits = logits.view(*logits.shape[:2])
        attn: Tensor = self._expert_weight_fn(logits)

        if self.training:
            self.update_dynamics(attn)

        # Generate dynamic weights by combining expert weights with attention
        # Einstein summation: weighted combination of expert kernels
        weight = torch.einsum("b e, e ... -> b ...", attn, self.weight)

        # Prepare for grouped convolution
        B = x.size(0)  # Batch size (including slices if applicable)

        # Reshape input: merge batch and input channels for grouped convolution
        x = rearrange(x, "b c2 ... -> 1 (b c2) ...")
        # Reshape weights: merge batch and output channels for grouped convolution
        weight = rearrange(weight, "b c1 c2  ... -> (b c1) c2 ...")

        # Perform the dynamic convolution using grouped convolution
        # Each sample in the batch uses its own dynamically generated kernel
        output = self._conv_fn(
            x,
            weight,
            bias=None,  # Bias is added separately
            stride=self.conv_config.stride,
            padding=padding,
            dilation=self.conv_config.dilation,
            groups=B * self.conv_config.groups  # Each batch element has its own group
        )

        # Reshape output back to original batch format
        output = rearrange(output, "1 (b c1) ... -> b c1 ...", b=B)

        # Add dynamic bias if enabled
        if self.bias is not None:
            bias = torch.einsum("b e, e c -> b c", attn, self.bias)
            output = output + broadcast_with(bias, output, dim=1)

        # Handle sliced input reconstruction
        if self.router_config.pool_size is not None:
            # Reshape from sliced format back to continuous sequence
            output = rearrange(output, "(b k) c1 t -> b c1 (k t)", k=K)
            # Trim to original output length to handle padding effects
            output = output[..., :output_length]

        return output

    def _slice_1d(self, input: Tensor, window_size: int):
        padding = self.conv_config.padding[0]
        dilation = self.conv_config.dilation[0]
        kernel_size = self.conv_config.kernel_size[0]
        stride = self.conv_config.stride[0]

        input = F.pad(input, [padding, padding])
        effective_kernels = (kernel_size - 1) * dilation + 1
        # assert effective_kernels % 2 == 1
        output_length = (input.size(-1) - effective_kernels) // stride + 1

        segment_pad = (effective_kernels - 1) // 2
        windows = window_size + 2 * segment_pad
        extra_padding = (windows - input.size(-1)) % window_size
        input = F.pad(input, [0, extra_padding])

        x = input.unfold(
            dimension=-1,
            size=windows,
            step=window_size,
        ) # (b c k t)
        return x, output_length


class DynamicConvTranspose(nn.Module, DynamicMixin):
    """
    Dynamic Transposed Convolution Module

    This module implements dynamic transposed convolution where the convolution weights are
    dynamically generated based on input features. It uses multiple expert kernels
    and adaptively combines them using attention weights computed from the input.
    """
    def __init__(
        self,
        conv_config: ConvTransposeConfig,
        router_config: Optional[RouterConfig] = None
    ):
        """
        Initialize the dynamic transposed convolution module after dataclass initialization.
        Sets up the router network, expert weights, and transposed convolution function.
        """
        super().__init__()

        if router_config is None:
            router_config = DynamicConfig()

        self.conv_config = conv_config
        self.router_config = router_config

        self.setup_dynamic_config(router_config)
        self.router = _create_router(conv_config, router_config)

        # Expert weights for transposed convolution.
        # Shape: (num_experts, in_channels, out_channels//groups, *kernel_size)
        # Note: For transposed conv, the weight layout is [in_channels, out_channels, ...]
        # compared to standard conv [out_channels, in_channels, ...]
        self.weight = nn.Parameter(torch.empty(
            self.router_config.num_experts,
            self.conv_config.in_channels, # Note the swap for transposed conv
            self.conv_config.out_channels // self.conv_config.groups,
            *self.conv_config.kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if self.conv_config.bias:
            self.bias = nn.Parameter(torch.empty(self.router_config.num_experts, self.conv_config.out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        # Select appropriate transposed convolution function based on dimensionality
        match self.conv_config.dims:
            case 1:
                self._conv_fn = nn.functional.conv_transpose1d
            case 2:
                self._conv_fn = nn.functional.conv_transpose2d
            case 3:
                self._conv_fn = nn.functional.conv_transpose3d
            case _:
                raise ValueError("Unsupported dimensionality")

        # Initialize parameters
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize parameters with appropriate methods.
        Uses Kaiming normal initialization for weights and zeros for biases.
        """
        # Initialize weights for each expert using Kaiming normal initialization
        for i in range(self.router_config.num_experts):
            nn.init.kaiming_normal_(
                self.weight[i],
                mode='fan_in',
                nonlinearity=self.router_config.act_type
            )

        # Initialize bias to zeros
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor):
        """
        Forward pass of the dynamic transposed convolution.

        Args:
            x (Tensor): Input tensor of shape (batch, in_channels, *spatial_dims)

        Returns:
            Tensor: Output tensor after dynamic transposed convolution,
                    shape (batch, out_channels, *output_spatial_dims)
        """
        if _fallback(x, self.router_config):
            padding = self.conv_config.padding
            output_padding = self.conv_config.output_padding
        else:
            assert self.conv_config.dims == 1, "Slicing currently only supported for 1D transposed convolution"
            x_slice, output_size = self._slice_1d(x, self.router_config.pool_size)
            K = x_slice.size(-2)
            T = self._output_size_1d(x)
            target_len = T - 2 * self.conv_config.padding[0] + self.conv_config.output_padding[0]
            x = rearrange(x_slice, "b c k t -> (b k) c t")
            padding = 0
            output_padding = 0

        # Generate attention weights using the router network
        logits: Tensor = self.router.forward(x) # Shape: (b, num_experts, 1, ...)
        logits = logits.view(*logits.shape[:2])
        attn: Tensor = self.expert_weight_fn(logits)

        if self.training:
            self.update_dynamics(attn)
        # Generate dynamic weights by combining expert weights with attention scores
        # Einstein summation: weighted combination of expert kernels
        # Result shape: (batch, in_channels, out_channels//groups, *kernel_size)
        weight = torch.einsum("b e, e i o ... -> b i o ...", attn, self.weight)

        # Prepare for grouped transposed convolution
        B = x.size(0)  # Batch size

        # Reshape input: merge batch and channel dimensions for grouped processing
        x = rearrange(x, "b c ... -> 1 (b c) ...")
        # Reshape weights: merge batch and input channel dimensions for grouped convolution
        # Target shape: (groups * batch * in_channels, out_channels//groups, *kernel_size)
        # For transposed conv, the group count affects how input channels are interpreted.
        weight = rearrange(weight, "b i o ... -> (b i) o ...")

        # Perform the dynamic transposed convolution using grouped convolution
        # Each sample in the batch uses its own dynamically generated kernel
        output = self._conv_fn(
            x,
            weight,
            bias=None,  # Bias is added separately later
            stride=self.conv_config.stride,
            padding=padding,
            output_padding=output_padding,
            dilation=self.conv_config.dilation,
            groups=B * self.conv_config.groups  # Each batch element has its own group
        )

        # Reshape output back to original batch format
        # Output shape: (batch, out_channels, *output_spatial_dims)
        output = rearrange(output, "1 (b o) ... -> b o ...", b=B)

        # Add dynamic bias if enabled
        if self.bias is not None:
            bias = torch.einsum("b e, e o -> b o", attn, self.bias)
            # Broadcast bias to match output spatial dimensions
            output = output + broadcast_with(bias, output, dim=1)

        if self.router_config.pool_size is not None:
            output = self._fold_1d(
                rearrange(output, "(b k) c t -> b (c t) k", k=K),
                output_size=output_size,
                window_size=self.router_config.pool_size,
                output_window_size=output.size(-1)
            )
            output = output[..., :target_len]

        return output

    def _slice_1d(self, x: Tensor, segment_size: int):
        extra_padding = (-x.size(-1)) % segment_size
        x = F.pad(x, [0, extra_padding])

        return x.unfold(
            dimension=-1,
            size=segment_size,
            step=segment_size,
        ), self._output_size_1d(x)

    @cached_property
    def _output_size_1d(self):
        """ Output size of 1D convolution
        """
        kernel_size= self.conv_config.kernel_size[0]
        stride = self.conv_config.stride[0]
        dilation = self.conv_config.dilation[0]
        def func(x: Tensor):
            return (x.size(-1) - 1) * stride + dilation * (kernel_size - 1) + 1
        return func

    def _fold_1d(
        self,
        x_fold: Tensor,
        output_size: int,
        window_size: int,
        output_window_size: int
    ):
        return F.fold(
            x_fold,
            (output_size, 1),
            (output_window_size, 1),
            stride=(self.conv_config.stride[0] * window_size, 1),
            padding=(self.conv_config.padding[0], 0)
        ).squeeze(-1)
# EOF