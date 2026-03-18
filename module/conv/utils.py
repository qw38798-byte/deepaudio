from dataclasses import dataclass, asdict
from typing import Optional

from torch import nn, Size

def size_nd(x: int | Size, n: int):
    if isinstance(x, int):
        return (x,) * n
    else:
        return x


def parse_pad(kernel_size: int, stride: int, dilation: int):
    assert stride == 1 or stride % 2 == 0
    if stride % 2 == 0:
        effective_kernel_size = (kernel_size - 1) * dilation + 1
        assert effective_kernel_size == 2 * stride
        return effective_kernel_size // 4
    else:
        assert kernel_size % 2 == 1
        return (kernel_size - 1) * dilation // 2


def _conv_nd(dims: int, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    else:
        raise ValueError(f"Unsupported number of dimensions: {dims}")


def _conv_transpose_nd(dims: int, *args, **kwargs):
    if dims == 1:
        return nn.ConvTranspose1d(*args, **kwargs)
    elif dims == 2:
        return nn.ConvTranspose2d(*args, **kwargs)
    elif dims == 3:
        return nn.ConvTranspose3d(*args, **kwargs)
    else:
        raise ValueError(f"Unsupported number of dimensions: {dims}")


@dataclass
class ConvConfig:
    """
    Args:
        dims (int): Number of spatial dimensions
        in_channels (int):
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int or tuple): Size of the convolving kernel
        stride (int or tuple, optional): Stride of the convolution. Default: 1
        padding (int, tuple or str, optional): Padding added to both sides of
            the input. Default: None
        dilation (int or tuple, optional): Spacing between kernel
            elements. Default: 1
        groups (int, optional): Number of blocked connections from input
            channels to output channels. Default: 1
        bias (bool, optional): If ``True``, adds a learnable bias to the
            output. Default: ``True``
        padding_mode (str, optional): ``'zeros'``, ``'reflect'``,
            ``'replicate'`` or ``'circular'``. Default: ``'zeros'``
    """
    dims: int
    in_channels: int
    out_channels: int
    kernel_size: int | Size
    stride: int | Size  = 1
    padding: Optional[int] = None
    dilation: int = 1
    groups: int = 1
    bias: bool = True
    padding_mode: str = "zeros"

    def __post_init__(self):
        # Convert kernel size, stride, and dilation to proper n-dimensional format
        self.kernel_size = size_nd(self.kernel_size, self.dims)
        self.stride = size_nd(self.stride, self.dims)
        self.dilation = size_nd(self.dilation, self.dims)

        # Calculate automatic padding for 'same' convolution behavior
        # This ensures output size matches input size when stride=1
        if self.padding is None:
            self.padding = [parse_pad(k, s, d) for k, s, d in zip(
                self.kernel_size, self.stride, self.dilation
            )]
        else:
            self.padding = size_nd(self.padding, self.dims)


class ConvTransposeConfig(ConvConfig):
    """
    Create a 1D, 2D, or 3D transposed convolution module.

    Args:
        in_channels (int): Number of channels in the input image
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int or tuple): Size of the convolving kernel
        stride (int or tuple, optional): Stride of the convolution. Default: 1
        padding (int, tuple or str, optional): Padding added to both sides of
            the input. Default: 0
        dilation (int or tuple, optional): Spacing between kernel
            elements. Default: 1
        groups (int, optional): Number of blocked connections from input
            channels to output channels. Default: 1
        bias (bool, optional): If ``True``, adds a learnable bias to the
            output. Default: ``True``
    """
    output_padding: int | Size = 0
    def __post_init__(self):
        super().__post_init__()
        self.output_padding = size_nd(self.output_padding, self.dims)


def conv_nd(config: ConvConfig):
    return _conv_nd(**asdict(config))


def conv_transpose_nd(config: ConvTransposeConfig):
    return _conv_transpose_nd(**asdict(config))
# EOF