from torch import Tensor


def exists(x):
    return x is not None


def broadcast_with(
    condition: Tensor,
    x: Tensor,
    dim: int = -1
):
    """
    Broadcast the condition tensor with x on the specified dimension.

    Args:
        condition: The condition tensor to be broadcasted. (b, d)
        x: The tensor to be broadcasted with. (b ... d ...)
        dim: The dimension of x to be broadcasted with. If negative, count from the end.

    Returns:
        A tensor with the shape of x, broadcasted with condition on the specified dimension.
    """
    if condition.ndim == 1:
        condition = condition[:, None]

    dim = dim + (x.ndim if dim < 0 else 0)
    left_ndim = dim - 1
    right_ndim = x.ndim - dim - 1

    return condition.view(
        condition.shape[0],
        *((1,) * left_ndim),
        condition.shape[1],
        *((1,) * right_ndim),
    )


def ema_update(
    x: Tensor,
    y: Tensor,
    *,
    momentum: float = None,
    decay: float = None,
) -> Tensor:
    assert exists(momentum) or exists(decay)
    if decay is None:
        return x * (1 - momentum) + y * momentum
    elif momentum is None:
        return x * decay + y * (1 - decay)
