import torch
import torch.nn.functional as F
from torch import nn, Tensor
from einops import rearrange

from .protocol import IntOrPair, OptionalIntOrPair, to_optional_pair, to_pair
from .router import ADTRouter2d


class DynamicConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntOrPair,
        num_experts: int,
        *,
        stride: IntOrPair = 1,
        dilation: IntOrPair = 1,
        groups: int = 1,
        bias: bool = True,
        pool_size: OptionalIntOrPair = None,
        router: nn.Module,
    ):
        super().__init__()

        self.router = router
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts
        self.kernel_size = to_pair(kernel_size)
        self.stride = to_pair(stride)
        self.dilation = to_pair(dilation)
        self.groups = groups
        self.pool_size = to_optional_pair(pool_size)

        self.weight = nn.Parameter(torch.empty(
            num_experts,
            out_channels,
            in_channels // groups,
            *self.kernel_size,
        ))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        effective_kernel = tuple(
            1 + (kernel - 1) * dilation
            for kernel, dilation in zip(self.kernel_size, self.dilation)
        )
        self.padding = tuple(
            (effective - 1) // 2
            for effective in effective_kernel
        )
        if self.pool_size is not None:
            for pool_dim, stride_dim, effective_dim in zip(
                self.pool_size,
                self.stride,
                effective_kernel,
            ):
                if stride_dim != 1:
                    assert effective_dim == 2 * stride_dim
                    assert pool_dim % effective_dim == 0
        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_normal_(self.weight[i])
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        x, output_hw, grid_shape = self._preprocess(x)
        attn_weights = self.router(x).view(-1, self.num_experts)
        output = self._apply_dynamic_conv(x, attn_weights)
        return self._postprocess(output, output_hw=output_hw, grid_shape=grid_shape)

    def manual_forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        x, output_hw, grid_shape = self._preprocess(x)
        if attn_weights.size(0) == 1:
            attn_weights = attn_weights.repeat(x.size(0), 1)
        output = self._apply_dynamic_conv(x, attn_weights)
        return self._postprocess(output, output_hw=output_hw, grid_shape=grid_shape)

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        weight = torch.einsum("be,eoihw->boihw", attn_weights, self.weight)

        batch_size = x.size(0)
        x_reshaped = rearrange(x, "b c h w -> 1 (b c) h w")
        weight_reshaped = rearrange(weight, "b o i h w -> (b o) i h w")
        output = F.conv2d(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            groups=batch_size * self.groups,
        )
        output = rearrange(output, "1 (b o) h w -> b o h w", b=batch_size)

        if self.bias is not None:
            bias = torch.einsum("be,eo->bo", attn_weights, self.bias)
            output = output + bias[..., None, None]
        return output

    def _preprocess(
        self,
        x: Tensor,
    ) -> tuple[Tensor, tuple[int, int] | None, tuple[int, int] | None]:
        if self.pool_size is None or (
            x.size(-2) < self.pool_size[0] or x.size(-1) < self.pool_size[1]
        ):
            x = F.pad(
                x,
                (
                    self.padding[1], self.padding[1],
                    self.padding[0], self.padding[0],
                ),
            )
            return x, None, None

        return self._spatial_slice_with_overlap(x)

    def _postprocess(
        self,
        output: Tensor,
        *,
        output_hw: tuple[int, int] | None,
        grid_shape: tuple[int, int] | None,
    ) -> Tensor:
        if output_hw is None or grid_shape is None:
            return output

        grid_h, grid_w = grid_shape
        output = rearrange(
            output,
            "(b gh gw) c ph pw -> b c gh gw ph pw",
            gh=grid_h,
            gw=grid_w,
        )
        output = rearrange(output, "b c gh gw ph pw -> b c (gh ph) (gw pw)")
        return output[..., :output_hw[0], :output_hw[1]]

    def _spatial_slice_with_overlap(
        self,
        x: Tensor,
    ) -> tuple[Tensor, tuple[int, int], tuple[int, int]]:
        x = F.pad(
            x,
            (
                self.padding[1], self.padding[1],
                self.padding[0], self.padding[0],
            ),
        )
        effective_kernel = tuple(
            1 + (kernel - 1) * dilation
            for kernel, dilation in zip(self.kernel_size, self.dilation)
        )
        output_hw = tuple(
            (x.size(-2 + i) - effective_kernel[i]) // self.stride[i] + 1
            for i in range(2)
        )

        segment_pad = tuple((effective - 1) // 2 for effective in effective_kernel)
        window_size = tuple(
            self.pool_size[i] + 2 * segment_pad[i]
            for i in range(2)
        )
        extra_pad_h = (window_size[0] - x.size(-2)) % self.pool_size[0]
        extra_pad_w = (window_size[1] - x.size(-1)) % self.pool_size[1]
        x = F.pad(x, (0, extra_pad_w, 0, extra_pad_h))

        unfolded = F.unfold(
            x,
            kernel_size=window_size,
            stride=self.pool_size,
        )
        grid_h = (x.size(-2) - window_size[0]) // self.pool_size[0] + 1
        grid_w = (x.size(-1) - window_size[1]) // self.pool_size[1] + 1
        x = rearrange(
            unfolded,
            "b (c h w) n -> (b n) c h w",
            c=x.size(1),
            h=window_size[0],
            w=window_size[1],
        )
        return x, output_hw, (grid_h, grid_w)


class DynamicConvTranspose2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: IntOrPair,
        num_experts: int,
        *,
        stride: IntOrPair = 1,
        dilation: IntOrPair = 1,
        groups: int = 1,
        bias: bool = True,
        output_padding: IntOrPair = 0,
        pool_size: OptionalIntOrPair = None,
        router: nn.Module,
    ):
        super().__init__()

        self.router = router
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts
        self.kernel_size = to_pair(kernel_size)
        self.stride = to_pair(stride)
        self.dilation = to_pair(dilation)
        self.output_padding = to_pair(output_padding)
        self.groups = groups
        self.pool_size = to_optional_pair(pool_size)

        self.weight = nn.Parameter(torch.empty(
            num_experts,
            in_channels,
            out_channels // groups,
            *self.kernel_size,
        ))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_channels))
        else:
            self.bias = self.register_parameter("bias", None)

        effective_kernel = tuple(
            1 + (kernel - 1) * dilation
            for kernel, dilation in zip(self.kernel_size, self.dilation)
        )
        self.padding = tuple(
            (effective - stride) // 2
            for effective, stride in zip(effective_kernel, self.stride)
        )
        self.reset_parameters()

    def reset_parameters(self):
        for i in range(self.num_experts):
            nn.init.kaiming_normal_(self.weight[i], mode="fan_out")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        x, recon_params = self._preprocess(x)
        attn_weights = self.router(x).view(-1, self.num_experts)
        output = self._apply_dynamic_conv(x, attn_weights)
        return self._postprocess(output, recon_params)

    def manual_forward(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        x, recon_params = self._preprocess(x)
        if attn_weights.size(0) == 1:
            attn_weights = attn_weights.repeat(x.size(0), 1)
        output = self._apply_dynamic_conv(x, attn_weights)
        return self._postprocess(output, recon_params)

    def _apply_dynamic_conv(self, x: Tensor, attn_weights: Tensor) -> Tensor:
        weight = torch.einsum("be,eiohw->biohw", attn_weights, self.weight)

        batch_size = x.size(0)
        x_reshaped = rearrange(x, "b c h w -> 1 (b c) h w")
        weight_reshaped = rearrange(weight, "b i o h w -> (b i) o h w")
        output = F.conv_transpose2d(
            x_reshaped,
            weight_reshaped,
            bias=None,
            stride=self.stride,
            padding=0,
            output_padding=0,
            dilation=self.dilation,
            groups=batch_size * self.groups,
        )
        output = rearrange(output, "1 (b o) h w -> b o h w", b=batch_size)

        if self.bias is not None:
            bias = torch.einsum("be,eo->bo", attn_weights, self.bias)
            output = output + bias[..., None, None]
        return output

    def _preprocess(self, x: Tensor) -> tuple[Tensor, dict | None]:
        if self.pool_size is None or (
            x.size(-2) < self.pool_size[0] or x.size(-1) < self.pool_size[1]
        ):
            return x, None

        x_sliced, output_hw, grid_shape = self._spatial_slice_without_overlap(x)
        x_processed = rearrange(
            x_sliced,
            "b n c h w -> (b n) c h w",
        )
        recon_params = {
            "grid_shape": grid_shape,
            "output_hw": output_hw,
            "target_hw": self._target_hw(x),
            "output_window_hw": self._calculate_output_hw_without_padding(x_processed),
        }
        return x_processed, recon_params

    def _postprocess(self, output: Tensor, recon_params: dict | None) -> Tensor:
        if recon_params is None:
            return self._crop_padding(output)

        grid_h, grid_w = recon_params["grid_shape"]
        output_window_h, output_window_w = recon_params["output_window_hw"]
        output = rearrange(
            output,
            "(b n) c h w -> b (c h w) n",
            n=grid_h * grid_w,
        )
        folded = F.fold(
            output,
            output_size=recon_params["output_hw"],
            kernel_size=(output_window_h, output_window_w),
            stride=(
                self.stride[0] * self.pool_size[0],
                self.stride[1] * self.pool_size[1],
            ),
            padding=self.padding,
        )
        target_h, target_w = recon_params["target_hw"]
        return folded[..., :target_h, :target_w]

    def _spatial_slice_without_overlap(
        self,
        x: Tensor,
    ) -> tuple[Tensor, tuple[int, int], tuple[int, int]]:
        extra_pad_h = (-x.size(-2)) % self.pool_size[0]
        extra_pad_w = (-x.size(-1)) % self.pool_size[1]
        x = F.pad(x, (0, extra_pad_w, 0, extra_pad_h))
        output_hw = self._calculate_output_hw_without_padding(x)
        patches = F.unfold(
            x,
            kernel_size=self.pool_size,
            stride=self.pool_size,
        )
        grid_h = x.size(-2) // self.pool_size[0]
        grid_w = x.size(-1) // self.pool_size[1]
        x = rearrange(
            patches,
            "b (c h w) n -> b n c h w",
            c=x.size(1),
            h=self.pool_size[0],
            w=self.pool_size[1],
        )
        return x, output_hw, (grid_h, grid_w)

    def _calculate_output_hw_without_padding(self, x: Tensor) -> tuple[int, int]:
        return tuple(
            (x.size(-2 + i) - 1) * self.stride[i]
            + self.dilation[i] * (self.kernel_size[i] - 1)
            + 1
            for i in range(2)
        )

    def _target_hw(self, x: Tensor) -> tuple[int, int]:
        output_hw = self._calculate_output_hw_without_padding(x)
        return (
            output_hw[0] - 2 * self.padding[0] + self.output_padding[0],
            output_hw[1] - 2 * self.padding[1] + self.output_padding[1],
        )

    def _crop_padding(self, output: Tensor) -> Tensor:
        h_pad, w_pad = self.padding
        h_end = output.size(-2) - h_pad + self.output_padding[0]
        w_end = output.size(-1) - w_pad + self.output_padding[1]
        return output[..., h_pad:h_end, w_pad:w_end]
