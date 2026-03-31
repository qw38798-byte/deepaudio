import torch
import torch.nn.functional as F
from torch import nn, Tensor

from deepaudio.module import ActType, NormType, Act, Norm
from deepaudio.module.dynamic_conv import (
    ADTRouter1d,
    ADTRouter2d,
    DynamicConv1d,
    DynamicConv2d,
    DynamicConvTranspose1d,
    DynamicConvTranspose2d,
)

from ..config import BackboneConfig, SkipConnection


def _conv_nd_params(value: int, ndim: int) -> int | tuple[int, int]:
    if ndim == 1:
        return value
    elif ndim == 2:
        return (value, value)
    else:
        raise ValueError(f"Unsupported ndim: {ndim}")


def _spatial_rank(x: Tensor, ndim: int) -> tuple[int, ...]:
    if ndim == 1:
        return (x.size(-1),)
    elif ndim == 2:
        return (x.size(-2), x.size(-1))
    else:
        raise ValueError(f"Unsupported ndim: {ndim}")


class BlockOps:
    def __init__(self, ndim: int):
        if ndim not in {1, 2}:
            raise ValueError(f"Unsupported convolution ndim: {ndim}")
        self.ndim = ndim
        if ndim == 1:
            self.dynamic_conv = DynamicConv1d
            self.dynamic_deconv = DynamicConvTranspose1d
            self.router = ADTRouter1d
            self.static_conv = nn.Conv1d
            self.static_deconv = nn.ConvTranspose1d
            self.residual_proj = nn.Conv1d
        else:
            self.dynamic_conv = DynamicConv2d
            self.dynamic_deconv = DynamicConvTranspose2d
            self.router = ADTRouter2d
            self.static_conv = nn.Conv2d
            self.static_deconv = nn.ConvTranspose2d
            self.residual_proj = nn.Conv2d


class ResidualConv(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        ndim: int,
        norm_type: NormType = NormType.GROUP,
        pre_norm: bool = True,
    ):
        super().__init__()
        ops = BlockOps(ndim)
        same_kernel_size = kernel_size if kernel_size % 2 == 1 else max(1, kernel_size - 1)
        kernel = _conv_nd_params(same_kernel_size, ndim)
        padding = _conv_nd_params(same_kernel_size // 2, ndim)
        self.norm = Norm(norm_type, channels)
        self.act = Act(ActType.SNAKE, channels=channels)
        self.conv = ops.static_conv(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel,
            stride=_conv_nd_params(1, ndim),
            padding=padding,
        )
        self.pre_norm = pre_norm

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        if self.pre_norm:
            x = self.norm(x)
            x = self.act(x)
            x = self.conv(x)
        else:
            x = self.conv(x)
            x = self.norm(x)
            x = self.act(x)
        return x + residual


class FusionConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        out_channels: int,
        ndim: int,
        pre_norm: bool = True,
    ):
        super().__init__()
        ops = BlockOps(ndim)

        conv_0 = ops.static_conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=_conv_nd_params(3, ndim),
            stride=_conv_nd_params(1, ndim),
            padding=_conv_nd_params(1, ndim),
        )

        conv_1 = ops.static_conv(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=_conv_nd_params(1, ndim),
            stride=_conv_nd_params(1, ndim),
        )

        if pre_norm:
            self.layers = nn.Sequential(
                Act(ActType.SNAKE, channels=in_channels),
                conv_0,
                Act(ActType.SNAKE, channels=out_channels),
                conv_1,
            )
        else:
            self.layers = nn.Sequential(
                conv_0,
                Act(ActType.SNAKE, channels=out_channels),
                conv_1,
                Act(ActType.SNAKE, channels=out_channels),
            )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class EncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        num_experts: int,
        *,
        pool_size: int | None = None,
        use_dynamic_conv: bool = True,
        ndim: int = 1,
        norm_type: NormType = NormType.GROUP,
        pre_norm: bool = True,
    ):
        super().__init__()
        ops = BlockOps(ndim)

        self.ndim = ndim
        self.norm = Norm(norm_type, in_channels)
        self.act = Act(ActType.SNAKE, channels=in_channels)
        kernel = _conv_nd_params(kernel_size, ndim)
        stride_value = _conv_nd_params(stride, ndim)
        self.pre_layers = nn.ModuleList()

        if use_dynamic_conv:
            self.pre_layers = nn.Identity()
            pool = None if pool_size is None else _conv_nd_params(pool_size, ndim)
            self.downsampler = ops.dynamic_conv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel,
                stride=stride_value,
                num_experts=num_experts,
                pool_size=pool,
                router=ops.router(
                    channels=in_channels,
                    num_experts=num_experts,
                ),
            )
        else:
            self.pre_layers = nn.Sequential(*[
                ResidualConv(
                    channels=in_channels,
                    kernel_size=kernel_size,
                    ndim=ndim,
                    norm_type=norm_type,
                    pre_norm=pre_norm,
                )
                for _ in range(max(0, num_experts - 1))
            ])
            padding = stride // 2 if stride != 1 else kernel_size // 2
            self.downsampler = ops.static_conv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel,
                stride=stride_value,
                padding=_conv_nd_params(padding, ndim),
            )
        self.pre_norm = pre_norm

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre_layers(x)

        if self.pre_norm:
            x = self.norm(x)
            x = self.act(x)
            x = self.downsampler(x)
        else:
            x = self.downsampler(x)
            x = self.norm(x)
            x = self.act(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        num_experts: int,
        *,
        pool_size: int | None = None,
        skip_connection: SkipConnection = SkipConnection.NONE,
        use_dynamic_conv: bool = True,
        ndim: int = 1,
        norm_type: NormType = NormType.GROUP,
        pre_norm: bool = True,
    ):
        super().__init__()
        ops = BlockOps(ndim)

        self.ndim = ndim
        self.skip_connection = skip_connection
        fusion_channels = out_channels * 2 if skip_connection == SkipConnection.CONCAT else out_channels
        self.norm = Norm(norm_type, in_channels)
        self.act = Act(ActType.SNAKE, channels=in_channels)
        kernel = _conv_nd_params(kernel_size, ndim)
        stride_value = _conv_nd_params(stride, ndim)
        pool = None if pool_size is None else _conv_nd_params(pool_size, ndim)

        if use_dynamic_conv:
            self.pre_layers = nn.Identity()
            self.upsampler = ops.dynamic_deconv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel,
                stride=stride_value,
                num_experts=num_experts,
                pool_size=pool,
                router=ops.router(
                    channels=in_channels,
                    num_experts=num_experts,
                ),
            )
        else:
            self.pre_layers = nn.Sequential(*[
                ResidualConv(
                    channels=in_channels,
                    kernel_size=kernel_size,
                    ndim=ndim,
                    norm_type=norm_type,
                    pre_norm=pre_norm,
                )
                for _ in range(max(0, num_experts - 1))
            ])
            padding = stride // 2 if stride != 1 else kernel_size // 2
            self.upsampler = ops.static_deconv(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel,
                stride=stride_value,
                padding=_conv_nd_params(padding, ndim),
            )

        self.post_fusion = FusionConv(
            in_channels=fusion_channels,
            out_channels=out_channels,
            ndim=ndim,
            pre_norm=pre_norm
        )
        self.pre_norm = pre_norm

    def _apply_skip(self, x: Tensor, buffer: Tensor | None) -> Tensor:
        if buffer is None:
            return x

        else:
            match self.skip_connection:
                case SkipConnection.NONE:
                    return x
                case SkipConnection.ADD:
                    return x + buffer
                case SkipConnection.CONCAT:
                    return torch.cat([x, buffer], dim=1)

    def forward(self, x: Tensor, buffer: Tensor | None = None) -> Tensor:
        x = self.pre_layers(x)

        if self.pre_norm:
            x = self.norm(x)
            x = self.act(x)
            x = self.upsampler(x)
        else:
            x = self.upsampler(x)
            x = self.norm(x)
            x = self.act(x)

        x = self._apply_skip(x, buffer)
        return self.post_fusion(x)


class Encoder(nn.Module):
    def __init__(
        self,
        config: BackboneConfig,
        *,
        ndim: int,
    ):
        super().__init__()

        dim_list = (config.base_channels, *config.block_channels)
        block_list = []
        self.ndim = ndim
        self.total_stride = 1
        routing_pool_size = config.router_pool_size

        for dim_in, dim_out, stride, num_experts in zip(
            dim_list[:-1],
            dim_list[1:],
            config.strides,
            config.experts_per_block,
        ):
            pool_size = routing_pool_size
            self.total_stride *= stride
            block_list.append(
                EncoderBlock(
                    in_channels=dim_in,
                    out_channels=dim_out,
                    kernel_size=2 * stride if stride != 1 else 3,
                    stride=stride,
                    num_experts=num_experts,
                    pool_size=pool_size,
                    use_dynamic_conv=config.use_dynamic_conv,
                    pre_norm=config.pre_norm,
                    ndim=ndim,
                )
            )
            if routing_pool_size is not None:
                routing_pool_size //= stride

        self.block_list = nn.ModuleList(block_list)

    def _pad_input(self, x: Tensor) -> tuple[Tensor, tuple[int, ...]]:
        original_shape = _spatial_rank(x, self.ndim)
        if self.total_stride <= 1:
            return x, original_shape

        if self.ndim == 1:
            pad_right = (-original_shape[0]) % self.total_stride
            if pad_right == 0:
                return x, original_shape
            return F.pad(x, (0, pad_right)), original_shape

        pad_h = (-original_shape[0]) % self.total_stride
        pad_w = (-original_shape[1]) % self.total_stride
        if pad_h == 0 and pad_w == 0:
            return x, original_shape
        return F.pad(x, (0, pad_w, 0, pad_h)), original_shape

    def forward(self, x: Tensor) -> tuple[Tensor, list[Tensor], tuple[int, ...]]:
        x, original_shape = self._pad_input(x)
        buffer_list = []
        for block in self.block_list:
            buffer_list.append(x)
            x = block(x)
        return x, buffer_list, original_shape


class Decoder(nn.Module):
    def __init__(
        self,
        config: BackboneConfig,
        *,
        ndim: int,
    ):
        super().__init__()

        dim_list = (config.base_channels, *config.block_channels)
        block_list = []
        resolution_list: list[int | None] = []
        routing_pool_size = config.router_pool_size
        for stride in config.strides:
            resolution_list.append(routing_pool_size)
            if routing_pool_size is not None:
                routing_pool_size //= stride

        for dim_in, dim_out, stride, num_experts, pool_size in zip(
            reversed(dim_list[:-1]),
            reversed(dim_list[1:]),
            reversed(config.strides),
            reversed(config.experts_per_block),
            reversed(resolution_list),
        ):
            block_list.append(
                DecoderBlock(
                    in_channels=dim_out,
                    out_channels=dim_in,
                    kernel_size=2 * stride if stride != 1 else 3,
                    stride=stride,
                    num_experts=num_experts,
                    pool_size=pool_size,
                    skip_connection=config.skip_connection,
                    use_dynamic_conv=config.use_dynamic_conv,
                    pre_norm=config.pre_norm,
                    ndim=ndim,
                )
            )

        self.ndim = ndim
        self.block_list = nn.ModuleList(block_list)

    def _trim_output(self, x: Tensor, output_shape: tuple[int, ...] | None) -> Tensor:
        if output_shape is None:
            return x
        if self.ndim == 1:
            return x[..., :output_shape[0]]
        return x[..., :output_shape[0], :output_shape[1]]

    def forward(
        self,
        x: Tensor,
        buffer_list: list[Tensor] | None = None,
        output_shape: tuple[int, ...] | None = None,
    ) -> Tensor:
        if buffer_list is None:
            buffer_list = [None] * len(self.block_list)
        else:
            buffer_list = list(reversed(buffer_list))

        for block, buffer in zip(self.block_list, buffer_list):
            x = block(x, buffer)

        return self._trim_output(x, output_shape)
