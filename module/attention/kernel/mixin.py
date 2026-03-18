from typing import List, Tuple

import torch
from torch import Tensor


class KernelMixin:
    _support_types: List[torch.dtype] = [torch.float16, torch.bfloat16]
    _default_type: torch.dtype = torch.bfloat16

    @classmethod
    def tensor(cls, x: Tensor):
        dtype = x.dtype
        if dtype not in cls._support_types:
            x = x.to(cls._default_type)
        return x

    @staticmethod
    def _check_kwargs(
        window_size: Tuple[int, int],
        causal: bool,
    ):
        if len(window_size) != 2:
            raise ValueError(f"window_size must be a 2-tuple, got {window_size}.")

        if causal and window_size != (-1, -1) and window_size[1] != 0:
            raise ValueError(
                f"window_size must be (-1, -1) or (win_len, 0) when causal=True, got {window_size}."
            )

# EOF