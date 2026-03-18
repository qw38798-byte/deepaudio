from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from einops import rearrange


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
        # Temporal Aware
        pool_size: Optional[int] = None,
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

        self.in_channels = in_channels
        self.num_experts = num_experts
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.pool_size = pool_size

        effective_kernels = 1 + (kernel_size - 1) * dilation

        if self.stride == 1:
            assert effective_kernels % 2 == 1
            self.padding = (effective_kernels - 1) // 2
        else:
            assert effective_kernels == 2 * stride
            self.padding = stride // 2

            if pool_size is not None:
                assert pool_size % effective_kernels == 0

        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize parameters with appropriate methods.
        Uses Kaiming normal initialization for weights and zeros for biases.
        """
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
        x, output_length, K = self._preprocess(x) # K is number of slices
        # 2. ROUTING: Compute attention weights for the sliced input
        attn_weights = self._compute_routing_weights(x) # Shape: (B*K, num_experts)
        # 3. DYNAMIC CONVOLUTION: Apply the convolution with dynamically combined weights
        output = self._apply_dynamic_conv(x, attn_weights)
        # 4. POSTPROCESS: Reconstruct the continuous sequence from slices
        output = self._postprocess(output, output_length, K)
        return output

    def manual_forward(self, x: Tensor, attn_weights: Tensor):
        assert attn_weights.ndim == 2
        x, output_length, K = self._preprocess(x) # K is number of slices
        if attn_weights.size(0) == 1:
            attn_weights = attn_weights.repeat(x.size(0), 1)
        output = self._apply_dynamic_conv(x, attn_weights)
        output = self._postprocess(output, output_length, K)
        return output

    def _preprocess(self, x: Tensor) -> Tuple[Tensor, int, Optional[int]]:
        """
        Preprocess input: apply temporal slicing and padding if needed.
        Returns:
            - processed_input: (B*K, C, L') or original x if no slicing
            - output_length: The expected length of the final output
            - K: Number of slices (None if no slicing)
        """
        if self.pool_size is None or x.size(-1) < self.pool_size:
            x = F.pad(x, (self.padding, self.padding))
            return x, None, None

        # Apply the core slicing algorithm from the paper
        x_sliced, output_length = self._temporal_slice_with_overlap(x)
        K = x_sliced.size(-2) # Number of slices (K)

        # Rearrange: (Batch, Channels, Num_Slices, Slice_Length) -> (Batch*Num_Slices, Channels, Slice_Length)
        x_processed = rearrange(x_sliced, "b c k t -> (b k) c t")
        return x_processed, output_length, K

    def _compute_routing_weights(self, x: Tensor) -> Tensor:
        """Compute attention weights using router and ADT."""
        attn_weights: Tensor = self.router(x)
        return attn_weights.view(-1, attn_weights.size(1))

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply the dynamic convolution operation."""
        # Dynamically combine expert weights
        # self.weight shape: (num_experts, C_out, C_in, kernel_size)
        weight = torch.einsum("be, eoci -> boci", attn_weights, self.weight) # (B, C_out, C_in, kernel_size)

        # ... (grouped convolution logic as before)
        B = x.size(0)
        x_reshaped = rearrange(x, "b c ... -> 1 (b c) ...")
        weight_reshaped = rearrange(weight, "b o i ... -> (b o) i ...")

        output = F.conv1d(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.stride,
            padding=0, # Padding was already handled in preprocessing!
            dilation=self.dilation,
            groups=B * self.groups
        )
        output = rearrange(output, "1 (b o) ... -> b o ...", b=B)

        # Handle dynamic bias
        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", attn_weights, self.bias)
            output = output + bias[..., None]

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

    def _temporal_slice_with_overlap(self, input: Tensor) -> Tuple[Tensor, int]:
        """
        The core innovation: slice input with overlapping windows and correct padding.
        This ensures context from adjacent slices is preserved, unlike naive reshaping.
        """
        padding = self.padding
        dilation = self.dilation
        kernel_size = self.kernel_size
        stride = self.stride

        input = F.pad(input, [padding, padding])
        effective_kernels = (kernel_size - 1) * dilation + 1
        output_length = (input.size(-1) - effective_kernels) // stride + 1

        segment_pad = (effective_kernels - 1) // 2
        windows = self.pool_size + 2 * segment_pad
        extra_padding = (windows - input.size(-1)) % self.pool_size
        input = F.pad(input, [0, extra_padding])

        x = input.unfold(
            dimension=-1,
            size=windows,
            step=self.pool_size,
        ) # (b, c, k, t)
        return x, output_length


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
        output_padding: int = 0,
        # Temporal Aware
        pool_size: Optional[int] = None,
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

        self.num_experts = num_experts
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        self.pool_size = pool_size

        effective_kernels = 1 + (kernel_size - 1) * dilation

        if self.stride == 1:
            assert effective_kernels % 2 == 1
            self.padding = (effective_kernels - 1) // 2
        else:
            assert effective_kernels == 2 * stride
            self.padding = self.stride // 2

        self.output_padding = output_padding

        # Initialize parameters
        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialize parameters with appropriate methods.
        Uses Kaiming normal initialization for weights and zeros for biases.
        """
        # Initialize weights for each expert using Kaiming normal initialization
        for i in range(self.num_experts):
            nn.init.kaiming_normal_(self.weight[i], mode='fan_out')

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
        if self.pool_size is None or x.size(-1) < self.pool_size:
            # Standard processing without slicing
            return x, None

        # Apply slicing with overlap preservation
        x_sliced, output_size = self._temporal_slice_without_overlap(x)
        K = x_sliced.size(-2)  # Number of slices

        # Calculate target length for final trimming
        padding = self.padding
        output_padding = self.output_padding
        target_len = self._calculate_output_size_without_padding_1d(x) - 2 * padding + output_padding

        # Rearrange for processing: (batch, channels, slices, time) -> (batch*slices, channels, time)
        x_processed = rearrange(x_sliced, "b c k t -> (b k) c t")

        # Prepare reconstruction parameters
        recon_params = {
            "num_slices": K,
            "output_size": output_size,
            "target_len": target_len,
            "window_size": self.pool_size,
            "output_window_size": self._calculate_output_size_without_padding_1d(x_processed)
        }

        return x_processed, recon_params

    def _temporal_slice_without_overlap(self, x: Tensor) -> Tuple[Tensor, int]:
        """Slice 1D input into non-overlapping segments."""
        segment_size = self.pool_size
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
        kernel_size = self.kernel_size
        stride = self.stride
        dilation = self.dilation
        # Formula for transposed convolution output size
        return (x.size(-1) - 1) * stride + dilation * (kernel_size - 1) + 1

    def _compute_routing_weights(self, x: Tensor) -> Tensor:
        """Compute attention weights using router and ADT."""
        attn_weights: Tensor = self.router(x)
        return attn_weights.view(-1, attn_weights.size(1))

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        """Apply the dynamic transposed convolution."""
        weight = torch.einsum("be, e i o ... -> b i o ...", attn_weights, self.weight) # (B, C_in, C_out, kernel_size)

        # Reshape for grouped convolution
        B = x.size(0)  # Batch size (may include slices)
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
            groups=B * self.groups  # Each batch element has its own group
        )

        # Reshape output back to (batch, out_channels, ...)
        output = rearrange(output, "1 (b o) ... -> b o ...", b=B)

        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", attn_weights, self.bias)
            output = output + bias[..., None]

        return output

    def _postprocess(self, output: Tensor, recon_params: dict) -> Tensor:
        """Reconstruct output from slices if slicing was used."""
        if recon_params is None:
            return output[..., self.padding: output.size(-1) - self.padding + self.output_padding]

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
            stride=(self.stride * recon_params["window_size"], 1),
            padding=(self.padding, 0)
        ).squeeze(-1)  # Remove the last dimension

        # Trim to target length
        return folded_output[..., :recon_params["target_len"]]
# EOF