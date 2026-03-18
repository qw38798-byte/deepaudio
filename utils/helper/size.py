from torch import Size, Tensor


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


def _slice_at_dim(t: Tensor, slice_obj: slice, dim: int):
    slices = [slice(None)] * t.ndim
    slices[dim] = slice_obj
    return t[slices]


def depad(input: Tensor, pad: Size):
    pad = list(pad)
    assert len(pad) % 2 == 0

    times = len(pad) // 2
    for time in range(times):
        dim = -time - 1
        L = input.size(dim)
        start = time * 2
        input = _slice_at_dim(input, slice(pad[start], L - pad[start + 1]), dim=dim)
    return input