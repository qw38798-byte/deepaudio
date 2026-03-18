import math

import torch
from torch import Tensor, nn


_PRIMES = (
    73856093,
    19349663,
    83492791,
    49979687,
    86028121,
    104395303,
    122949829,
    141650939,
    162900967,
    179426549,
)


class RandomProjection(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        groups: int,
        num_buckets: int,
        proj_times: int = 8,
    ):
        super().__init__()

        self.num_embeddings = num_embeddings
        self.groups = groups
        self.num_buckets = num_buckets
        self.proj_times = proj_times

        if self.num_buckets <= 0:
            raise ValueError(f"`num_buckets` must be positive, got {self.num_buckets}.")
        if self.num_buckets & (self.num_buckets - 1) != 0:
            raise ValueError("`num_buckets` must be a power of 2 for fast modulo.")
        if self.proj_times > len(_PRIMES):
            raise ValueError(
                f"`proj_times` ({self.proj_times}) exceeds available primes ({len(_PRIMES)})."
            )
        if self.groups <= 0:
            raise ValueError(f"`groups` must be positive, got {self.groups}.")
        if self.num_embeddings <= 1:
            raise ValueError(f"`num_embeddings` must be greater than 1, got {self.num_embeddings}.")

        width = math.floor(2 * math.sqrt(self.groups * ((self.num_embeddings - 1) ** 2) / 12))
        self.register_buffer(
            "_bin_width",
            torch.tensor(float(width), dtype=torch.float32),
        )
        self.register_buffer(
            "_mod_mask",
            torch.tensor(self.num_buckets - 1, dtype=torch.long),
        )
        self.register_buffer(f"_coeff", torch.randn(self.proj_times, self.groups))
        self.register_buffer(f"_offset", torch.rand(self.proj_times, self.groups) * width)
        self.register_buffer(
            "_primes_moded",
            torch.tensor(_PRIMES[:self.proj_times], dtype=torch.long) & self._mod_mask,
        )

    def forward(self, indices: Tensor) -> Tensor:
        """
        Args:
            indices: Tensor of shape (B, T, G), where G == groups.

        Returns:
            Tensor of shape (B, T) with dtype long in [0, num_buckets).
        """
        if indices.ndim != 3:
            raise ValueError(f"Expected 3D indices (B, T, G), got shape={tuple(indices.shape)}.")

        bsz, tsz, groups = indices.shape
        if groups != self.groups:
            raise ValueError(f"Expected G to be {self.groups}, got {groups}.")

        centered = indices - self.num_embeddings // 2
        out = torch.zeros(bsz, tsz, device=indices.device, dtype=torch.long)

        coeff = getattr(self, f"_coeff")[:, None, None, :]
        offset = getattr(self, f"_offset")[:, None, None, :]
        proj = (coeff * centered[None] + offset).sum(dim=-1) # K B T
        bins = torch.floor(proj / self._bin_width).to(torch.long) & self._mod_mask
        bins = (self._primes_moded[:, None, None] * bins) & self._mod_mask
        out = (bins.sum(dim=0)) & self._mod_mask
        return out


__all__ = ["RandomProjection"]
