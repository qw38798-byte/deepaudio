import warnings
from dataclasses import dataclass
from typing import Optional, Literal, Tuple

import torch
import torch.nn.functional as F
from torch import nn, Size, Tensor
from einops import rearrange

from deepaudio.utils.helper import broadcast_with, depad
from deepaudio.module.dirichlet_tempering import ADTConfig, ADT

from .utils import ConvConfig, ConvTransposeConfig, conv_nd
from .eca import eca_kernel_size
from ..act import ActType, Act
from ..wrapper import adaptive_avg_pool_nd, adaptive_max_pool_nd


@dataclass
class RouterConfig:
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
    num_experts: int
    reduction: Optional[int] = None
    pool_size: Optional[int] = None
    pool_mode: Literal["avg", "max"] = "avg"
    act_type: ActType = ActType.RELU

    def __post_init__(self):
        self.act_type = str(self.act_type)

        if self.pool_size is None:
            warnings.warn(
                f"pool_size is None, make sure it is intended"
            )


@dataclass
class BaseConfig:
    conv_config: ConvConfig
    router_config: Optional[RouterConfig] = None
    adt_config: Optional[ADTConfig] = None

    _default_experts = 4
    def __post_init__(self):
        if self.router_config is None:
            self.router_config = RouterConfig(num_experts=self._default_experts)
        if self.adt_config is None:
            self.adt_config = ADTConfig(num_experts=self._default_experts, disabled=True)

    @property
    def in_channels(self):
        return self.conv_config.in_channels

    @property
    def groups(self):
        return self.conv_config.groups


@dataclass
class DynamicConvConfig(BaseConfig):
    # TODO: separable dynamic convolution for more experts!

    def __post_init__(self):
        super().__post_init__()
        assert self.router_config.num_experts == self.adt_config.num_experts
        _valid_dynamic_conv(self.conv_config, self.router_config)

    @classmethod
    def from_kwargs(
        cls,
        dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Size,
        stride: int | Size  = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        num_experts: int = 8,
        reduction: Optional[int] = None,
        pool_size: Optional[int] = None,
        pool_mode: Literal["avg", "max"] = "avg",
        act_type: ActType = ActType.RELU,
        strategy: Literal["std", "var", "range"] = "std",
        betas: Tuple[float, float, float] = (0.9, 0.9, 0.9),
        prior_strength: int = 0,
        iterations: int = 0,
        temperature: Literal["log1p", "log"] = "log1p",
        disabled: bool = False, #! Only for comparison
        detect_anomaly: bool = False,
        dropout: Optional[float] = None
    ):
        conv_config = ConvConfig(
            dims=dims,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        router_config = RouterConfig(
            num_experts=num_experts,
            reduction=reduction,
            pool_size=pool_size,
            pool_mode=pool_mode,
            act_type=act_type,
        )

        adt_config = ADTConfig(
            num_experts=num_experts,
            strategy=strategy,
            betas=betas,
            prior_strength=prior_strength,
            minka_iters=iterations,
            temperature=temperature,
            disabled=disabled,
            detect_anomaly=detect_anomaly,
            dropout=dropout
        )
        return cls(conv_config=conv_config, router_config=router_config, adt_config=adt_config)


class DynamicConv(nn.Module):
    """
    Dynamic Convolution Module

    This module implements dynamic convolution where the convolution weights are
    dynamically generated based on input features. It uses multiple expert kernels
    and adaptively combines them using attention weights computed from the input.
    """
    def __init__(self, config: DynamicConvConfig):
        """
        Initialize the dynamic convolution module after dataclass initialization.
        Sets up the router network, expert weights, and convolution function.
        """
        super().__init__()

        _valid_dynamic_conv(config.conv_config, config.router_config)

        self.config = config

        self.adt = ADT(config.adt_config)

        self.router = _create_router(config)

        # Expert weights: multiple convolution kernels
        # Shape: (num_experts, out_channels, in_channels//groups, *kernel_size)
        self.weight = nn.Parameter(torch.empty(
            config.router_config.num_experts,
            config.conv_config.out_channels,
            config.conv_config.in_channels // config.conv_config.groups,
            *config.conv_config.kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if config.conv_config.bias:
            self.bias = nn.Parameter(torch.empty(config.router_config.num_experts, config.conv_config.out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        # Select appropriate convolution function based on dimensionality
        match config.conv_config.dims:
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
        return self.config.router_config.num_experts

    def reset_parameters(self):
        """
        Initialize parameters with appropriate methods.
        Uses Kaiming normal initialization for weights and zeros for biases.
        """
        # Initialize weights for each expert using Kaiming normal initialization
        for i in range(self.config.router_config.num_experts):
            nn.init.kaiming_normal_(
                self.weight[i],
                mode='fan_out',
                nonlinearity=self.config.router_config.act_type
            )

        # Initialize bias to zeros
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the dynamic convolution.
        Preserves the critical temporal slicing innovation.
        """

        # 1. PREPROCESS: Handle temporal slicing and padding if configured
        x, output_length, K = self._preprocess(x) # K is number of slices

        # 2. ROUTING: Compute attention weights for the sliced input
        attn_weights = self._compute_routing_weights(x) # Shape: (B*K, num_experts)

        # 3. DYNAMIC CONVOLUTION: Apply the convolution with dynamically combined weights
        output = self._apply_dynamic_conv(x, attn_weights)

        # 4. POSTPROCESS: Reconstruct the continuous sequence from slices
        output = self._postprocess(output, output_length, K)
        return output
        # return output

    def _preprocess(self, x: Tensor) -> Tuple[Tensor, int, Optional[int]]:
        """
        Preprocess input: apply temporal slicing and padding if needed.
        Returns:
            - processed_input: (B*K, C, L') or original x if no slicing
            - output_length: The expected length of the final output
            - K: Number of slices (None if no slicing)
        """
        if _fallback(x, self.config.router_config):
            x = F.pad(x, _unfold_pad(self.config.conv_config.padding))
            return x, None, None

        # --- CRITICAL PART: Temporal Slicing with Overlap ---
        assert self.config.conv_config.dims == 1, "Slicing only for 1D"

        # Apply the core slicing algorithm from the paper
        x_sliced, output_length = self._temporal_slice_with_overlap(
            x,
            self.config.router_config.pool_size,
            self.config.conv_config
        )
        K = x_sliced.size(-2) # Number of slices (K)

        # Rearrange: (Batch, Channels, Num_Slices, Slice_Length) -> (Batch*Num_Slices, Channels, Slice_Length)
        x_processed = rearrange(x_sliced, "b c k t -> (b k) c t")
        return x_processed, output_length, K

    def _compute_routing_weights(self, x: Tensor) -> Tensor:
        """Compute attention weights using router and ADT."""
        logits: Tensor = self.router(x)  # Shape: (B, num_experts, ...)
        logits = logits.view(-1, logits.size(1)) # Flatten to (B, num_experts)
        attn_weights = self.adt(logits) # Apply Adaptive Dirichlet Tempering
        return attn_weights

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply the dynamic convolution operation."""
        # Dynamically combine expert weights
        # self.weight shape: (num_experts, C_out, C_in, kernel_size)
        weight = torch.einsum("be, eoci -> boci", attn_weights, self.weight) # (B, C_out, C_in, kernel_size)

        # ... (grouped convolution logic as before)
        B = x.size(0)
        x_reshaped = rearrange(x, "b c ... -> 1 (b c) ...")
        weight_reshaped = rearrange(weight, "b o i ... -> (b o) i ...")

        output = self._conv_fn(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.config.conv_config.stride,
            padding=0, # Padding was already handled in preprocessing!
            dilation=self.config.conv_config.dilation,
            groups=B * self.config.conv_config.groups
        )
        output = rearrange(output, "1 (b o) ... -> b o ...", b=B)

        # Handle dynamic bias
        if self.bias is not None:
            dynamic_bias = torch.einsum("be, eo -> bo", attn_weights, self.bias)
            output = output + broadcast_with(dynamic_bias, output, dim=1)

        return output

    def _postprocess(self, output: Tensor, output_length: int, K: Optional[int]) -> Tensor:
        """Postprocess output: reconstruct from slices if necessary."""
        if K is None:
            # No slicing was applied, just return the output
            return output

        # --- CRITICAL PART: Reconstruct continuous sequence from slices ---
        # output shape: (B*K, C_out, L')
        output = rearrange(output, "(b k) c t -> b c k t", k=K)
        # Use overlap-add or other windowing function here to merge slices and avoid artifacts
        # This is a simplified version assuming the slicing method handles reconstruction
        output = rearrange(output, "b c k t -> b c (k t)")

        # Trim to the exact calculated output length to remove padding artifacts
        return output[..., :output_length]

    def _temporal_slice_with_overlap(
        self,
        input: Tensor,
        window_size: int,
        conv_config: ConvConfig
    ) -> Tuple[Tensor, int]:
        """
        The core innovation: slice input with overlapping windows and correct padding.
        This ensures context from adjacent slices is preserved, unlike naive reshaping.
        """
        padding = conv_config.padding[0]
        dilation = conv_config.dilation[0]
        kernel_size = conv_config.kernel_size[0]
        stride = conv_config.stride[0]

        input = F.pad(input, [padding, padding])
        effective_kernels = (kernel_size - 1) * dilation + 1
        output_length = (input.size(-1) - effective_kernels) // stride + 1

        segment_pad = (effective_kernels - 1) // 2
        windows = window_size + 2 * segment_pad
        extra_padding = (windows - input.size(-1)) % window_size
        input = F.pad(input, [0, extra_padding])

        x = input.unfold(
            dimension=-1,
            size=windows,
            step=window_size,
        ) # (b, c, k, t)
        return x, output_length


@dataclass
class DynamicConvTransposeConfig(BaseConfig):
    def __post_init__(self):
        assert self.router_config.num_experts == self.adt_config.num_experts
        # _valid_dynamic_conv(self.conv_config, self.router_config)
        super().__post_init__()

    @classmethod
    def from_kwargs(
        cls,
        dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Size,
        stride: int | Size  = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        num_experts: int = 8,
        reduction: Optional[int] = None,
        pool_size: Optional[int] = None,
        pool_mode: Literal["avg", "max"] = "avg",
        act_type: ActType = ActType.RELU,
        strategy: Literal["std", "var", "range"] = "std",
        betas: Tuple[float, float, float] = (0.9, 0.9, 0.9),
        prior_strength: int = 0,
        iterations: int = 0,
        temperature: Literal["log1p", "log"] = "log1p",
        disabled: bool = False, #! Only for comparison
        detect_anomaly: bool = False,
        dropout: Optional[float] = None,
    ):
        conv_config = ConvTransposeConfig(
            dims=dims,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

        router_config = RouterConfig(
            num_experts=num_experts,
            reduction=reduction,
            pool_size=pool_size,
            pool_mode=pool_mode,
            act_type=act_type,
        )

        adt_config = ADTConfig(
            num_experts=num_experts,
            strategy=strategy,
            betas=betas,
            prior_strength=prior_strength,
            minka_iters=iterations,
            temperature=temperature,
            disabled=disabled,
            detect_anomaly=detect_anomaly,
            dropout=dropout,
        )

        return cls(conv_config=conv_config, router_config=router_config, adt_config=adt_config)


class DynamicConvTranspose(nn.Module):
    """
    Dynamic Transposed Convolution Module

    This module implements dynamic transposed convolution where the convolution weights are
    dynamically generated based on input features. It uses multiple expert kernels
    and adaptively combines them using attention weights computed from the input.
    """
    def __init__(self, config: DynamicConvTransposeConfig):
        """
        Initialize the dynamic transposed convolution module after dataclass initialization.
        Sets up the router network, expert weights, and transposed convolution function.
        """
        super().__init__()

        self.config = config

        self.router = _create_router(config)

        self.adt = ADT(config.adt_config)

        # Expert weights for transposed convolution.
        # Shape: (num_experts, in_channels, out_channels//groups, *kernel_size)
        # Note: For transposed conv, the weight layout is [in_channels, out_channels, ...]
        # compared to standard conv [out_channels, in_channels, ...]
        self.weight = nn.Parameter(torch.empty(
            config.router_config.num_experts,
            config.conv_config.in_channels, # Note the swap for transposed conv
            config.conv_config.out_channels // config.conv_config.groups,
            *config.conv_config.kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if config.conv_config.bias:
            self.bias = nn.Parameter(torch.empty(config.router_config.num_experts, config.conv_config.out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        # Select appropriate transposed convolution function based on dimensionality
        match config.conv_config.dims:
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
        for i in range(self.config.router_config.num_experts):
            nn.init.kaiming_normal_(
                self.weight[i],
                mode='fan_in',
                nonlinearity=self.config.router_config.act_type
            )

        # Initialize bias to zeros
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the dynamic transposed convolution.
        Handles both standard operation and temporal slicing with reconstruction.
        """
        # 1. PREPROCESS: Handle input slicing if configured
        x, reconstruction_params = self._preprocess(x)

        # 2. ROUTING: Compute attention weights for dynamic weighting
        attn_weights = self._compute_routing_weights(x)

        # 3. APPLY TRANSPOSED CONVOLUTION: Execute the actual operation
        output = self._apply_dynamic_conv(x, attn_weights)

        # 4. POSTPROCESS: Reconstruct output if slicing was used
        output = self._postprocess(output, reconstruction_params)

        return output

    def _preprocess(self, x: Tensor) -> Tuple[Tensor, Optional[dict]]:
        """
        Preprocess input: handle slicing and padding if configured.

        Returns:
            processed_input: The input tensor, possibly sliced
            reconstruction_params: Parameters needed for output reconstruction
        """
        if _fallback(x, self.config.router_config):
            # Standard processing without slicing
            return x, None

        assert self.config.conv_config.dims == 1, "Slicing only supported for 1D"

        # Apply slicing with overlap preservation
        x_sliced, output_size = self._temporal_slice_without_overlap(x)
        K = x_sliced.size(-2)  # Number of slices

        # Calculate target length for final trimming
        padding = self.config.conv_config.padding[0]
        output_padding = self.config.conv_config.output_padding[0]
        target_len = self._calculate_output_size_without_padding_1d(x) - 2 * padding + output_padding

        # Rearrange for processing: (batch, channels, slices, time) -> (batch*slices, channels, time)
        x_processed = rearrange(x_sliced, "b c k t -> (b k) c t")

        # Prepare reconstruction parameters
        recon_params = {
            "num_slices": K,
            "output_size": output_size,
            "target_len": target_len,
            "window_size": self.config.router_config.pool_size,
            "output_window_size": self._calculate_output_size_without_padding_1d(x_processed)
        }

        return x_processed, recon_params

    def _temporal_slice_without_overlap(self, x: Tensor) -> Tuple[Tensor, int]:
        """Slice 1D input into non-overlapping segments."""
        segment_size = self.config.router_config.pool_size
        extra_padding = (-x.size(-1)) % segment_size
        x_padded = F.pad(x, [0, extra_padding])

        # Unfold into segments
        x_sliced = x_padded.unfold(
            dimension=-1,
            size=segment_size,
            step=segment_size,
        )

        return x_sliced, self._calculate_output_size_without_padding_1d(x_padded)

    def _calculate_output_size_without_padding_1d(self, x: Tensor) -> int:
        """Calculate output size for 1D transposed convolution without padding."""
        kernel_size = self.config.conv_config.kernel_size[0]
        stride = self.config.conv_config.stride[0]
        dilation = self.config.conv_config.dilation[0]
        # Formula for transposed convolution output size
        return (x.size(-1) - 1) * stride + dilation * (kernel_size - 1) + 1

    def _compute_routing_weights(self, x: Tensor) -> Tensor:
        """Compute attention weights using router and ADT."""
        logits: Tensor = self.router(x)  # Shape: (batch, num_experts, ...)
        logits = logits.view(-1, logits.size(1))  # Flatten to (batch, num_experts)
        attn_weights = self.adt(logits)  # Apply Adaptive Dirichlet Tempering
        return attn_weights

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply the dynamic transposed convolution."""
        weight = torch.einsum("be, e i o ... -> b i o ...", attn_weights, self.weight) # (B, C_in, C_out, kernel_size)

        # Reshape for grouped convolution
        B = x.size(0)  # Batch size (may include slices)
        x_reshaped = rearrange(x, "b c ... -> 1 (b c) ...")
        weight_reshaped = rearrange(weight, "b i o ... -> (b i) o ...")

        # Perform transposed convolution
        output = self._conv_fn(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.config.conv_config.stride,
            padding=0,
            output_padding=0,
            dilation=self.config.conv_config.dilation,
            groups=B * self.config.conv_config.groups  # Each batch element has its own group
        )

        # Reshape output back to (batch, out_channels, ...)
        output = rearrange(output, "1 (b o) ... -> b o ...", b=B)

        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", attn_weights, self.bias)
            output = output + broadcast_with(bias, output, dim=1)

        return output

    def _postprocess(self, output: Tensor, recon_params: dict) -> Tensor:
        """Reconstruct output from slices if slicing was used."""
        if recon_params is None:
            return depad(output, _unfold_pad(self.config.conv_config.padding, self.config.conv_config.output_padding))

        # Rearrange for folding: (batch*slices, channels, time) -> (batch, channels*time, slices)
        output_reshaped = rearrange(
            output,
            "(b k) c t -> b (c t) k",
            k=recon_params["num_slices"]
        )

        # Use fold to reconstruct the continuous signal
        folded_output = F.fold(
            output_reshaped,
            output_size=(recon_params["output_size"], 1),  # Output spatial size
            kernel_size=(recon_params["output_window_size"], 1),
            stride=(self.config.conv_config.stride[0] * recon_params["window_size"], 1),
            padding=(self.config.conv_config.padding[0], 0)
        ).squeeze(-1)  # Remove the last dimension

        # Trim to target length
        return folded_output[..., :recon_params["target_len"]]


def _create_router(config: DynamicConvConfig):
    # Router network: generates attention weights for expert selection based on input features.
    if config.router_config.reduction is None:
        conv = nn.Sequential(
            conv_nd(ConvConfig(
                dims=config.conv_config.dims,
                in_channels=config.conv_config.in_channels,
                out_channels=config.conv_config.in_channels,
                kernel_size=eca_kernel_size(config.conv_config.in_channels),
            )),
            Act(config.router_config.act_type, channels=config.conv_config.in_channels),
        )
        hidden_size = config.conv_config.in_channels
    else:
        # Architecture: conv_nd -> Activation -> conv_nd -> Activation
        hidden_size = config.conv_config.in_channels // config.router_config.reduction
        conv = nn.Sequential(
        # First convolution block to reduce channels for routing computation
            conv_nd(ConvConfig(
                dims=config.conv_config.dims,
                in_channels=config.conv_config.in_channels,
                out_channels=hidden_size,
                kernel_size=3,
            )),
            Act(config.router_config.act_type, channels=hidden_size),
            # Second convolution block for further processing
            conv_nd(ConvConfig(
                dims=config.conv_config.dims,
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=3,
            )),
            Act(config.router_config.act_type, channels=hidden_size),
        )

    # Select pooling function based on pool_mode
    match config.router_config.pool_mode:
        case "avg":
            _create_pool = adaptive_avg_pool_nd
        case "max":
            _create_pool = adaptive_max_pool_nd

    router = nn.Sequential(
        conv,
        # Global spatial pooling to aggregate spatial information into a channel descriptor
        _create_pool(config.conv_config.dims, 1),
        # Final 1x1 convolution to produce expert attention weights (one per expert)
        conv_nd(ConvConfig(
            dims=config.conv_config.dims,
            in_channels=hidden_size,
            out_channels=config.router_config.num_experts,
            kernel_size=1
        ))
    )
    return router


def _unfold_pad(pad: Size, output_padding: Size = None):
    """Convert transposed convolution padding to F.pad-compatible format.

    Args:
        pad: Padding sizes from transposed convolution
        output_padding: Output padding from transposed convolution

    Returns:
        A list of padding values in format [left_0, right_0, left_1, right_1, ...]
        where right_i = left_i - output_padding_i
    """
    if output_padding is None:
        output_padding = [0] * len(pad)
    return [val for dim in range(len(pad)) for val in (pad[dim], pad[dim] - output_padding[dim])]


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
# EOF