from typing import Literal, Optional, Tuple, Any
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from einops import rearrange

from ..helper import Conv1dHelper


@dataclass
class PreprocessCache:
    num_segments: int
    output_size: int


class DynamicConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_experts: int,
        # Conv
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding: int | None = None,
        padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        # Temporal Aware
        segment_size: Optional[int] = None,
        #
        causal: bool = False,
        boundary_aware: bool = True,
        *,
        router: nn.Module | None,
    ):
        """
        Initialize the dynamic convolution module after dataclass initialization.
        Sets up the router network, expert weights, and convolution function.
        """
        super().__init__()

        self.router = router

        # Expert weights: multiple convolution kernels
        # Shape: (num_experts, out_channels, in_channels//groups, *kernel_size)
        self.weight = nn.Parameter(torch.empty(
            num_experts,
            out_channels,
            in_channels // groups,
            kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        # Convolution parameters
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.padding = Conv1dHelper.infer_padding(
            kernel_size=self.kernel_size,
            stride=self.stride,
            dilation=self.dilation
        ) if padding is None else padding
        self.padding_mode = padding_mode

        # Dynamic Convolution Parameters
        self.num_experts = num_experts
        self.segment_size = segment_size

        if self.router is not None:
            Conv1dHelper.validate_dynamic_conv_args(
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                segment_size=self.segment_size
            )

        # Extra Parameters
        self.causal = causal
        self.boundary_aware = boundary_aware

        self.reset_parameters()

    @property
    def effective_kernel_size(self) -> int:
        return 1 + (self.kernel_size - 1) * self.dilation

    def reset_parameters(self):
        # Initialize weights for each expert using Kaiming normal initialization
        for i in range(self.num_experts):
            nn.init.kaiming_normal_(self.weight[i])

        # Initialize bias to zeros
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the dynamic convolution.
        Preserves the critical temporal slicing innovation.
        """
        # 1. PREPROCESS: Handle temporal slicing and padding if configured
        x, cache = self._preprocess(x)
        # 2. ROUTING: Compute attention weights for the sliced input
        expert_weights = self._compute_expert_weights(x) # Shape: (B*K, num_experts)
        # 3. DYNAMIC CONVOLUTION: Apply the convolution with dynamically combined weights
        output = self._apply_conv(x, expert_weights)
        # 4. POSTPROCESS: Reconstruct the continuous sequence from slices
        output = self._postprocess(output, cache)
        return output

    def forward_manually(self, x: Tensor, expert_weights: Tensor):
        assert expert_weights.ndim == 2
        x, cache = self._preprocess(x)
        if expert_weights.size(0) == 1:
            expert_weights = expert_weights.repeat(x.size(0), 1)
        output = self._apply_conv(x, expert_weights)
        output = self._postprocess(output, cache)
        return output

    def _calculate_output_size(self, x: Tensor) -> int:
        return (x.size(-1) - self.effective_kernel_size) // self.stride + 1

    def _preprocess(self, x: Tensor) -> Tuple[Tensor, dict[str, Any]]:
        """
        Preprocess input: apply temporal slicing and padding if needed.
        Returns:
            - processed_input: (B*K, C, L') or original x if no slicing
            - output_length: The expected length of the final output
            - num_segments: Number of slices (None if no slicing)
        """
        if self.padding_mode == "zeros":
            padding_mode = "constant"
        else:
            padding_mode = self.padding_mode

        if self.causal:
            x = F.pad(x, (2 * self.padding, 0), mode=padding_mode)
        else:
            x = F.pad(x, (self.padding, self.padding), mode=padding_mode)

        # No slicing
        if self.segment_size is None or x.size(-1) < self.segment_size:
            return x, PreprocessCache(
                num_segments=None,
                output_size=None,
            )

        output_size = self._calculate_output_size(x)

        if self.boundary_aware:
            segments = Conv1dHelper.slice_segments(
                x,
                segment_size=self.segment_size,
                effective_kernel_size=self.effective_kernel_size,
                drop_last=self.causal
            )
        else:
            segments = x.unfold(
                dimension=-1,
                size=self.segment_size,
                step=self.segment_size
            )

        num_segments = segments.size(2)
        # Rearrange: (Batch, Channels, num_segments, Slice_Length) -> (Batch*num_segments, Channels, Slice_Length)
        x_processed = rearrange(segments, "b c k t -> (b k) c t")
        return x_processed, PreprocessCache(
            num_segments=num_segments,
            output_size=output_size
        )

    def _compute_expert_weights(self, x: Tensor) -> Tensor:
        if self.router is None:
            raise ValueError("Router network must be provided or forward manually.")
        expert_weights: Tensor = self.router(x)
        return expert_weights.view(-1, expert_weights.size(1))

    def _apply_conv(self, x: Tensor, expert_weights: Tensor) -> Tensor:
        # Dynamically combine expert weights
        # self.weight shape: (num_experts, C_out, C_in, kernel_size)
        weight = torch.einsum("be, eoci -> boci", expert_weights, self.weight) # (B, C_out, C_in, kernel_size)

        # ... (grouped convolution logic as before)
        batch_size = x.size(0)
        x_reshaped = rearrange(x, "b c ... -> 1 (b c) ...")
        weight_reshaped = rearrange(weight, "b o i ... -> (b o) i ...")

        output = F.conv1d(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.stride,
            padding=0 if self.boundary_aware else self.padding,
            dilation=self.dilation,
            groups=batch_size * self.groups
        )
        output = rearrange(output, "1 (b o) ... -> b o ...", b=batch_size)

        # Handle dynamic bias
        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", expert_weights, self.bias)
            output = output + bias[..., None]

        return output

    def _postprocess(self, output: Tensor, cache: PreprocessCache) -> Tensor:
        """Postprocess output: reconstruct from slices if necessary."""
        if cache.num_segments is None:
            # No slicing was applied, just return the output
            return output

        output = rearrange(output, "(b k) c t -> b c (k t)", k=cache.num_segments)
        return output[..., :cache.output_size]


class DynamicConvTranspose1d(nn.Module):
    """
    Dynamic Transposed Convolution Module

    This module implements dynamic transposed convolution where the convolution weights are
    dynamically generated based on input features. It uses multiple expert kernels
    and adaptively combines them using attention weights computed from the input.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_experts: int,
        # Conv
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        # padding_mode: Literal["zeros", "reflect", "replicate", "circular"] = "zeros",
        output_padding: int = 0,
        # Temporal Aware
        segment_size: Optional[int] = None,
        #
        # causal: bool = False,
        # boundary_aware: bool = False,
        *,
        router: nn.Module,
    ):
        """
        Initialize the dynamic convolution module after dataclass initialization.
        Sets up the router network, expert weights, and convolution function.
        """
        super().__init__()

        self.router = router

        # Expert weights: multiple convolution kernels
        # Shape: (num_experts, out_channels, in_channels//groups, *kernel_size)
        self.weight = nn.Parameter(torch.empty(
            num_experts,
            in_channels,
            out_channels // groups,
            kernel_size
        ))

        # Expert biases (optional)
        # Shape: (num_experts, out_channels)
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts

        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.padding = Conv1dHelper.infer_padding(
            kernel_size=self.kernel_size,
            stride=self.stride,
            dilation=self.dilation
        )

        self.output_padding = output_padding

        self.segment_size = segment_size
        # self.boundary_aware = boundary_aware

        Conv1dHelper.validate_conv_args(
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation
        )

        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_normal_(self.weight[i], mode='fan_out')

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the dynamic transposed convolution.
        Handles both standard operation and temporal slicing with reconstruction.
        """
        # 1. PREPROCESS: Handle input slicing if configured
        x, cache = self._preprocess(x)

        # 2. ROUTING: Compute attention weights for dynamic weighting
        expert_weights = self._compute_experts_weights(x)

        # 3. APPLY TRANSPOSED CONVOLUTION: Execute the actual operation
        output = self._apply_conv(x, expert_weights)

        # 4. POSTPROCESS: Reconstruct output if slicing was used
        output = self._postprocess(output, cache)

        return output

    def forward_manually(self, x: Tensor, expert_weights: Tensor) -> Tensor:
        assert expert_weights.ndim == 2
        x, cache = self._preprocess(x)
        if expert_weights.size(0) == 1:
            expert_weights = expert_weights.repeat(x.size(0), 1)
        output = self._apply_conv(x, expert_weights)
        output = self._postprocess(output, cache)
        return output

    def _preprocess(self, x: Tensor) -> Tuple[Tensor, Optional[dict]]:
        if self.segment_size is None or x.size(-1) < self.segment_size:
            # Standard processing without slicing
            return x, PreprocessCache(
                num_segments=None,
                output_size=None
            )

        segments = Conv1dHelper.unfold(
            x,
            size=self.segment_size,
            step=self.segment_size,
        )
        num_segments = segments.size(-2)

        # Rearrange for processing: (batch, channels, slices, time) -> (batch*slices, channels, time)
        x_processed = rearrange(segments, "b c k t -> (b k) c t")

        return x_processed, PreprocessCache(
            num_segments=num_segments,
            output_size=self._calcalate_output_size(x.size(-1)),
        )

    def _calculate_output_size_without_padding(self, input_size: int) -> int:
        """Calculate output size for 1D transposed convolution without padding."""
        # Formula for transposed convolution output size
        return (input_size - 1) * self.stride + self.dilation * (self.kernel_size - 1) + 1

    def _calcalate_output_size(self, input_size: int) -> int:
        return self._calculate_output_size_without_padding(input_size) - self.padding * 2 + self.output_padding

    def _calculate_input_size(self, output_size_without_padding: int) -> int:
        return (output_size_without_padding - 1 - self.dilation * (self.kernel_size - 1)) // self.stride + 1

    def _compute_experts_weights(self, x: Tensor) -> Tensor:
        """Compute attention weights using router and ADT."""
        expert_weights: Tensor = self.router(x)
        return expert_weights.view(-1, expert_weights.size(1))

    def _apply_conv(self, x: Tensor, expert_weights: Tensor) -> Tensor:
        """Apply the dynamic transposed convolution."""
        weight = torch.einsum("be, e i o ... -> b i o ...", expert_weights, self.weight) # (B, C_in, C_out, kernel_size)

        # Reshape for grouped convolution
        batch_size = x.size(0)  # Batch size (may include slices)
        x_reshaped = rearrange(x, "b c ... -> 1 (b c) ...")
        weight_reshaped = rearrange(weight, "b i o ... -> (b i) o ...")

        # Perform transposed convolution
        output = F.conv_transpose1d(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.stride,
            padding=0,
            output_padding=0,
            dilation=self.dilation,
            groups=batch_size * self.groups  # Each batch element has its own group
        )

        # Reshape output back to (batch, out_channels, ...)
        output = rearrange(output, "1 (b o) ... -> b o ...", b=batch_size)

        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", expert_weights, self.bias)
            output = output + bias[..., None]

        return output

    def _postprocess(
        self,
        output: Tensor,
        cache: PreprocessCache
    ) -> Tensor:
        # No slicing was applied, just return the output
        if cache.num_segments is None:
            return output[..., self.padding: output.size(-1) - self.padding + self.output_padding]

        # Rearrange for folding: (batch*slices, channels, time) -> (batch, channels*time, slices)
        output_reshaped = rearrange(
            output,
            "(b k) c t -> b (c t) k",
            k=cache.num_segments
        )

        # Use fold to reconstruct the continuous signal
        folded_output = F.fold(
            output_reshaped,
            output_size=(
                self._calculate_output_size_without_padding(cache.num_segments * self.segment_size),
                1
            ),  # Output spatial size
            kernel_size=(
                self._calculate_output_size_without_padding(self.segment_size),
                1
            ),
            stride=(self.stride * self.segment_size, 1),
            padding=(self.padding, 0)
        ).squeeze(-1)  # Remove the last dimension

        # Trim to target length
        return folded_output[..., :cache.output_size]
# EOF
