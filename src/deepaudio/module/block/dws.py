from abc import ABC, abstractmethod

from torch import Tensor, nn
from torch.nn import functional as F

from ..act import ActType, Act
from ..norm import NormType, Norm

from ..helper import ConvHelper, Conv1dHelper


class BaseDepthwiseSeparableConv(nn.Module, ABC):
    """Abstract depthwise-separable convolution block.

    Subclasses only need to provide the convolution operator (`Conv1d`/`Conv2d`)
    and can reuse the shared depthwise -> pointwise wiring.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] | None = None,
        dilation: int | tuple[int, ...] = 1,
        bias: bool = True,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        causal: bool = False,
    ) -> None:
        super().__init__()

        conv_cls = self.conv_cls
        if padding is None:
            padding = self.conv_helper.infer_padding(
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation
            )
        self.padding = padding
        self.causal = causal

        self.depthwise = conv_cls(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
        )

        self.norm = Norm(norm_type, in_channels)
        self.act = Act(act_type)

        self.pointwise = conv_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias,
        )

    @property
    @abstractmethod
    def conv_cls(self) -> type[nn.Module]:
        """Concrete convolution class, e.g., `nn.Conv1d`."""

    @property
    @abstractmethod
    def conv_helper(self) -> ConvHelper: ...

    @abstractmethod
    def pad(self, x: Tensor) -> Tensor: ...

    def forward(self, x: Tensor) -> Tensor:
        x = self.pad(x)
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.act(x)
        return self.pointwise(x)


class DepthwiseSeparableConv1d(BaseDepthwiseSeparableConv):
    @property
    def conv_cls(self) -> type[nn.Module]:
        return nn.Conv1d

    @property
    def conv_helper(self) -> Conv1dHelper:
        return Conv1dHelper

    def pad(self, x):
        if self.causal:
            return F.pad(x, (2 * self.padding, 0))
        return F.pad(x, (self.padding, self.padding))


class DepthwiseSeparableConv2d(BaseDepthwiseSeparableConv):
    @property
    def conv_cls(self) -> type[nn.Module]:
        return nn.Conv2d
# EOF
