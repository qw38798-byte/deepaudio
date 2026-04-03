from typing import Literal

from torch import Tensor
from torch.nn import functional as F

from .conv import ConvHelper


PadMode = Literal[
    "constant", "reflect", "replicate", "circular",
]

Size_Nd = int | tuple[int, ...]


def _scalar_nd(ndim: int, scalar: Size_Nd):
    if isinstance(scalar, int):
        return (scalar,) * ndim
    else:
        assert len(scalar) == ndim
    return scalar


def _effective_kernel_size(
    kernel_size: int,
    dilation: int,
) -> int:
    return (kernel_size - 1) * dilation + 1


def _infer_padding(
    kernel_size: int,
    stride: int,
    dilation: int,
) -> int:
    effective_kernel_size = _effective_kernel_size(kernel_size, dilation)
    if stride == 1:
        return (effective_kernel_size - 1) // 2
    elif stride % 2 == 0:
        return stride // 2
    else:
        raise ValueError(
            "Unsupported Conv1d setup for automatic padding: "
            f"kernel_size={kernel_size}, dilation={dilation}, stride={stride}. "
            "Expected stride=1 or an even stride."
        )


def _infer_padding_nd(
    ndim: int,
    kernel_size: Size_Nd,
    stride: Size_Nd,
    dilation: Size_Nd,
):
    kernel_size = _scalar_nd(ndim, kernel_size)
    stride = _scalar_nd(ndim, stride)
    dilation = _scalar_nd(ndim, dilation)
    return tuple(_infer_padding(k, s, d) for k, s, d in zip(kernel_size, stride, dilation))


class Conv1dHelper(ConvHelper):
    infer_padding = staticmethod(_infer_padding)

    @staticmethod
    def validate_conv_args(
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int,
    ) -> None:
        if kernel_size <= 0:
            raise ValueError(f"`kernel_size` must be positive, got {kernel_size}.")
        if stride <= 0:
            raise ValueError(f"`stride` must be positive, got {stride}.")
        if dilation <= 0:
            raise ValueError(f"`dilation` must be positive, got {dilation}.")
        if padding < 0:
            raise ValueError(f"`padding` must be non-negative, got {padding}.")

    @staticmethod
    def validate_dynamic_conv_args(
        kernel_size: int,
        stride: int,
        padding: int,
        dilation: int,
        segment_size: int | None,
    ) -> None:
        Conv1dHelper.validate_conv_args(kernel_size, stride, padding, dilation)

        if segment_size is not None and segment_size <= 0:
            raise ValueError(f"`segment_size` must be positive when provided, got {segment_size}.")

        effective_kernel_size = _effective_kernel_size(kernel_size, dilation)

        # The case of stride = 1
        if stride == 1:
            # Only support odd kernel size
            if effective_kernel_size % 2 == 0:
                raise ValueError(
                    "DynamicConv1d requires odd effective kernel size when stride=1: "
                    f"kernel_size={kernel_size}, dilation={dilation}, "
                    f"effective_kernel_size={effective_kernel_size}."
                )
            # Only support same padding
            else:
                expected_padding = (effective_kernel_size - 1) // 2
                if padding != expected_padding:
                    raise ValueError(
                        "DynamicConv1d requires same padding when stride=1: "
                        f"got padding={padding}, expected={expected_padding} "
                        f"(kernel_size={kernel_size}, dilation={dilation}, "
                        f"effective_kernel_size={effective_kernel_size})."
                    )
        # The case of even stride
        elif stride % 2 == 0:
            # The ouput length = input length / stride
            expected_kernel_size = 2 * stride
            if effective_kernel_size != expected_kernel_size:
                raise ValueError(
                    "DynamicConv1d requires effective_kernel_size == 2 * stride when stride is even: "
                    f"got effective_kernel_size={effective_kernel_size}, expected={expected_kernel_size} "
                    f"(kernel_size={kernel_size}, dilation={dilation}, stride={stride})."
                )
            expected_padding = stride // 2
            if padding != expected_padding:
                raise ValueError(
                    "DynamicConv1d requires padding == stride // 2 when stride is even: "
                    f"got padding={padding}, expected={expected_padding} (stride={stride})."
                )
            # segment_size must be a multiple of stride
            if segment_size is not None:
                if segment_size % stride != 0:
                    raise ValueError(
                        "DynamicConv1d requires segment_size to be a multiple of stride when stride is even: "
                        f"got segment_size={segment_size}, stride={stride}."
                    )
        else: # The case of stride = 3, 5, etc is not supported
            raise ValueError(
                "Unsupported stride for DynamicConv1d: "
                f"stride={stride}. Only stride=1 or even stride is supported."
            )

    @staticmethod
    def unfold(
        x: Tensor, # (B, C, L)
        size: int,
        step: int,
        drop_last: bool = False,
        padding_mode: PadMode | Literal["zeros"] = "constant",
    ):
        if padding_mode == "zeros":
            padding_mode = "constant"

        if not drop_last:
            padding_tail = (size - x.size(-1)) % step
            x = F.pad(
                x,
                (0, padding_tail),
                mode=padding_mode,
            )

        return x.unfold(
            dimension=-1,
            size=size,
            step=step
        )

    @staticmethod
    def slice_segments(
        x: Tensor, # (B, C, L)
        segment_size: int,
        effective_kernel_size: int,
        drop_last: bool = False,
        padding_mode: PadMode | Literal["zeros"] = "zeros",
    ):
        window_size = segment_size + effective_kernel_size - 1

        return Conv1dHelper.unfold(
            x,
            size=window_size,
            step=segment_size,
            drop_last=drop_last,
            padding_mode=padding_mode
        )
