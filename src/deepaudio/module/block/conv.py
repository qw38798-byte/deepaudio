from typing import Optional

from torch import nn, Size, Tensor

from ..norm import NormType, Norm
from ..act import ActType, Act


class ConvBlock(nn.Module):
    def __init__(
        self,
        dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Size,
        stride: int | Size  = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        output_padding: Optional[int] = None,
        is_transpose: bool = False,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        pre_norm: bool = True,
        weight_norm: bool = False,
        spectral_norm: bool = False,
    ):
        super().__init__()

        self.dims = dims
        # Conv
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.padding_mode = padding_mode
        # Transpose
        self.output_padding = output_padding
        self.is_transpose = is_transpose
        # Norm
        self.norm_type = norm_type
        # Act
        self.act_type = act_type
        # Other
        self.pre_norm = pre_norm
        self.weight_norm = weight_norm
        self.spectral_norm = spectral_norm

        self.conv = self._create_transpose_conv() if self.is_transpose else self._create_conv()
        self.norm = Norm(self.norm_type, self.in_channels if self.pre_norm else self.out_channels)
        self.activ = Act(self.act_type)

    def forward(self, x: Tensor):
        if self.pre_norm:
            x = self.activ(x)
            x = self.norm(x)
            x = self.conv(x)
        else:
            x = self.conv(x)
            x = self.norm(x)
            x = self.activ(x)
        return x

    @property
    def conv_kwargs(self):
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            "padding": self.padding,
            "dilation": self.dilation,
            "groups": self.groups,
            "bias": self.bias,
            "padding_mode": self.padding_mode,
        }

    def _create_conv(self):
        match self.dims:
            case 1:
                return nn.Conv1d(**self.conv_kwargs)
            case 2:
                return nn.Conv2d(**self.conv_kwargs)
            case 3:
                return nn.Conv3d(**self.conv_kwargs)
            case _:
                raise NotImplementedError

    def _create_transpose_conv(self):
        conv_kwargs = self.conv_kwargs
        conv_kwargs["output_padding"] = self.output_padding
        match self.dims:
            case 1:
                return nn.ConvTranspose1d(**conv_kwargs)
            case 2:
                return nn.ConvTranspose2d(**conv_kwargs)
            case 3:
                return nn.ConvTranspose3d(**conv_kwargs)
            case _:
                raise NotImplementedError
# EOF