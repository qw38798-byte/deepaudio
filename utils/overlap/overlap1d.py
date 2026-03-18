import torch
from torch import Tensor, nn
from einops import rearrange


class Overlap1d:
    def __init__(
        self,
        size: int,
        step: int,
        dimension: int = -1,
    ):
        if size <= 0:
            raise ValueError(f"`size` must be positive, got {size}.")
        if step <= 0:
            raise ValueError(f"`step` must be positive, got {step}.")
        self.dimension = dimension
        self.size = size
        self.step = step

    @staticmethod
    def _canonical_dim(dim: int, ndim: int):
        if not -ndim <= dim < ndim:
            raise IndexError(f"`dimension` out of range for ndim={ndim}: {dim}")
        return dim % ndim

    def unfold(self, x: Tensor) -> Tensor:
        dim = self._canonical_dim(self.dimension, x.ndim)
        if x.size(dim) < self.size:
            raise ValueError(
                f"Input size {x.size(dim)} at dim={dim} is smaller than size {self.size}."
            )
        if (x.size(dim) - self.size) % self.step != 0:
            raise ValueError(
                f"Input size {x.size(dim)} - size {self.size} is not divisible by step {self.step}"
            )
        # Match torch semantics exactly:
        # target dim -> number of chunks N, and chunk size L is appended at the end.
        return x.unfold(dim, self.size, self.step)

    def fold(self, x: Tensor, normalized: bool = True) -> Tensor:
        if x.ndim < 3:
            raise ValueError(f"`x` must have at least 3 dims, got {tuple(x.shape)}")

        # `x` is expected to follow torch.unfold layout:
        # original target dim replaced by N, and L at the last dim.
        dim = self._canonical_dim(self.dimension, x.ndim - 1)
        x = x.movedim(dim, -2)  # B ... N L

        N, L = x.shape[-2:]
        if L != self.size:
            raise ValueError(f"Expected chunk length L={self.size}, but got L={L}.")

        T = (N - 1) * self.step + self.size
        B, *extra_dims = x.shape[:-2]
        x = rearrange(x, "B ... N L -> (B ...) L N")
        kernel_size = (self.size, 1)
        stride = (self.step, 1)

        # (B ...) (1 L) N
        x_f = nn.functional.fold(
            x,
            output_size=(T, 1),
            kernel_size=kernel_size,
            stride=stride
        )  # (B ...) 1 T 1
        if normalized:
            denom = nn.functional.fold(
                torch.ones_like(x),
                output_size=(T, 1),
                kernel_size=kernel_size,
                stride=stride
            )
            x_f = x_f / denom

        x_f = rearrange(x_f, "(B E) 1 T 1 -> B E T", B=B).reshape(B, *extra_dims, T)
        x_f = x_f.movedim(-1, dim)
        return x_f
# EOF
