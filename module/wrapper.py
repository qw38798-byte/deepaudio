import torch

from copy import deepcopy
from einops import rearrange
from einops.layers.torch import Rearrange

from torch import nn, Size, Tensor
from typing import Callable, Any, Tuple


def avg_pool_nd(
    dims: int,
    kernel_size: int | Size,
    stride: int | Size,
    padding: int | Size = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
):
    """
    Create a 1D, 2D, or 3D average pooling module.

    Args:
        kernel_size: the size of the window
        stride: the stride of the window. Default value is :attr:`kernel_size`
        padding: implicit zero padding to be added on both sides
        ceil_mode: when True, will use `ceil` instead of `floor` to compute the output shape
        count_include_pad: when True, will include the zero-padding in the averaging calculation
    """
    pool_classes = {1: nn.AvgPool1d, 2: nn.AvgPool2d, 3: nn.AvgPool3d}

    if dims not in pool_classes:
        raise ValueError(f"unsupported dimensions: {dims}")

    return pool_classes[dims](
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
    )


def adaptive_avg_pool_nd(
    dims: int,
    output_size: int | Size
):
    """
    Create a 1D, 2D, or 3D average pooling module.

    Args:
        output_size: the target output size :math:`L_{out}`.
    """
    pool_classes = {
        1: nn.AdaptiveAvgPool1d,
        2: nn.AdaptiveAvgPool2d,
        3: nn.AdaptiveAvgPool3d
    }

    if dims not in pool_classes:
        raise ValueError(f"unsupported dimensions: {dims}")

    return pool_classes[dims](output_size=output_size)


def adaptive_max_pool_nd(
    dims: int,
    output_size: int | Size
):
    """
    Create a 1D, 2D, or 3D maximum pooling module.

    Args:
        output_size: the target output size :math:`L_{out}`.
    """
    pool_classes = {
        1: nn.AdaptiveMaxPool1d,
        2: nn.AdaptiveMaxPool2d,
        3: nn.AdaptiveMaxPool3d
    }

    if dims not in pool_classes:
        raise ValueError(f"unsupported dimensions: {dims}")

    return pool_classes[dims](output_size=output_size)


def batch_nd(
    dims: int,
    num_features: int,
    eps: float = 1e-5,
    momentum: float = 0.1,
    affine: bool = True,
    tracking_running_stats: bool = True
):
    """
    Args:
        num_features: number of features or channels :math:`C` of the input
        eps: a value added to the denominator for numerical stability.
            Default: 1e-5
        momentum: the value used for the running_mean and running_var
            computation. Can be set to ``None`` for cumulative moving average
            (i.e. simple average). Default: 0.1
        affine: a boolean value that when set to ``True``, this module has
            learnable affine parameters. Default: ``True``
        track_running_stats: a boolean value that when set to ``True``, this
            module tracks the running mean and variance, and when set to ``False``,
            this module does not track such statistics, and initializes statistics
            buffers :attr:`running_mean` and :attr:`running_var` as ``None``.
            When these buffers are ``None``, this module always uses batch statistics.
            in both training and eval modes. Default: ``True``
    """
    norm_classes = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d, 3: nn.BatchNorm3d}

    if dims not in norm_classes:
        raise ValueError(f"unsupported dimensions: {dims}")

    return norm_classes[dims](
        num_features=num_features,
        eps=eps,
        momentum=momentum,
        affine=affine,
        tracking_running_stats=tracking_running_stats
    )


def pixel_shuffle_nd(dims: int, upscale_factor):
    """
    Rearrange elements in a tensor according to an upscaling factor.

    Rearranges elements in a tensor of shape :math:`b, (C r^k) d1 ... dk`
    to a tensor of shape :math:`b C (d1 r) ... (dk r)`, where r is an upscale factor.

    Args:
        dims (int): _description_

        upscale_factor (int): factor to increase spatial resolution by
    """
    if dims == 2 and isinstance(upscale_factor, int):
        return nn.PixelShuffle(upscale_factor)
    elif dims == 1:
        return Rearrange("b (c f) t -> b c (t f)", f=upscale_factor)


def pixel_unshuffle_nd(dims: int, downscale_factor):
    """ Reverse the PixelShuffle operation.

    Reverses the :class:`~torch.nn.PixelShuffle` operation by rearranging elements
    in a tensor of shape :math:`b C (d1 r) ... (dk r)` to a tensor of shape
    :math:`b, (C r^k) d1 ... dk`, where r is a downscale factor.

    Args:
        dims (int): _description_

        downscale_factor (int): factor to decrease spatial resolution by
    """
    if dims == 2 and isinstance(downscale_factor, int):
        return nn.PixelUnshuffle(downscale_factor)
    elif dims == 1:
        return Rearrange(pattern="b c (t f) -> b (c f) t", f=downscale_factor)


def checkpoint(
    func: Callable[[Any], Any],
    inputs: Tuple[Any],
    flag: bool,
    *,
    use_reentrant: bool = False,
    debug: bool = False):
    """
    Evaluate a function without caching intermediate activations, allowing for
    reduced memory at the expense of extra compute in the backward pass.

    Args:
        function (Callable[[Any], Any]):
            describes what to run in the forward pass of the model or
            part of the model. It should also know how to handle the inputs
            passed as the tuple. For example, in LSTM, if user passes
            ``(activation, hidden)``, :attr:`function` should correctly use the
            first input as ``activation`` and the second input as ``hidden``

        inputs (Tuple[Any]):
            args for function, passed as `function(*inputs)`

        use_reentrant (bool):
            specify whether to use the activation checkpoint variant that
            requires reentrant autograd. This parameter should be passed
            explicitly. In version 2.5 we will raise an exception if
            ``use_reentrant`` is not passed. If ``use_reentrant=False``,
            ``checkpoint`` will use an implementation that does not require
            reentrant autograd. This allows ``checkpoint`` to support additional
            functionality, such as working as expected with
            ``torch.autograd.grad`` and support for keyword arguments input into
            the checkpointed function.

        debug (bool, optional): If ``True``, error messages will also include
            a trace of the operators ran during the original forward computation
            as well as the recomputation. This argument is only supported if
            ``use_reentrant=False``.
    """
    if flag:
        from torch.utils.checkpoint import checkpoint as _checkpoint
        # Use pytorch's activation checkpointing.  This has support for fp16 autocast
        return _checkpoint(func, *inputs, use_reentrant=use_reentrant, debug=debug)
    else:
        return func(*inputs)


def group_apply(
    num_groups: int,
    func_or_module: Callable[[Tensor], Tensor],
    shared: bool = True
):
    """
    A wrapper that groups the input channels into subgroups and applies the same
    function to each group.

    The function is applied to the last dimension, i.e., [..., (n d_in)] -> [..., (n d_out)].

    Args:
        num_groups (int):
            The number of groups to split the input channels into.

        func_or_module (Callable[[Tensor], Tensor]):
            The function/module to apply to each group.

        shared (bool):
            If false, deepcopy module for each gourp.

    Returns:
        A function that maps [..., (n d_in)] to [..., (n d_out)]
    """
    if isinstance(func_or_module, nn.Module):
        return GroupedModule(num_groups, func_or_module, shared)
    else:
        func = func_or_module

    def wrapper(x: Tensor):
        x = rearrange(x, "b ... (n d) -> (b n) ... d", n=num_groups)
        x = torch.vmap(func)(x)
        return rearrange(x, "(b n) ... d -> b ... (n d)", n=num_groups)

    return wrapper


class GroupedModule(nn.Module):
    def __init__(self, num_groups, module: nn.Module, shared: bool = True):
        super().__init__()
        self.num_groups = num_groups
        self.shared = shared

        if shared:
            self.module = module
            self.forward = group_apply(num_groups, module.forward)
        else:
            self.module_list = nn.ModuleList([deepcopy(module) for _ in range(num_groups)])
            self.forward = self._forward

    def _forward(self, x: Tensor):
        x_list = rearrange(x, "b ... (n d) -> n b ... d", n=self.num_groups)
        x_list = [module(x) for x, module in zip(x_list, self.module_list)]
        return torch.stack(x_list, dim=-2).flatten(-2)


class FormatAdapter(nn.Module):
    def __init__(
        self,
        module: nn.Module,
        input_pattern: str = "b t c",
        output_pattern: str = "b c t",
        revert: bool = True
    ):
        super().__init__()
        self.module = module
        self.input_pattern = input_pattern
        self.output_pattern = output_pattern
        self.revert = revert

    def forward(self, x):
        x = rearrange(x, self.input_pattern + " -> " + self.output_pattern)
        x = self.module(x)
        if self.revert:
            x = rearrange(x, self.output_pattern + " -> " + self.input_pattern)
        return x
# EOF