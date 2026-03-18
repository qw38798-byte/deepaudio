from typing import Tuple, Optional

import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.module.attention.protocol import Kernel

from .mixin import KernelMixin


class Torch(KernelMixin, Kernel):
    # Keep full precision for torch SDP path; this is mainly used for
    # numerical parity/debugging rather than max throughput.
    _support_types = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
    _default_type = torch.float32

    @staticmethod
    def _right_aligned_causal_mask(q_len: int, k_len: int, device: torch.device):
        """
        Build a right-aligned causal mask to match flash-attn semantics when q_len != k_len.
        keep(i, j) <=> j <= i + (k_len - q_len)
        """
        i = torch.arange(q_len, device=device)[:, None]
        j = torch.arange(k_len, device=device)[None, :]
        mask = j <= (i + (k_len - q_len))
        return mask[None]

    @staticmethod
    def _right_aligned_window_mask(
        q_len: int,
        k_len: int,
        *,
        left: int,
        right: int,
        device: torch.device,
    ):
        """
        Match flash-attn local window semantics:
        query i attends keys in [i + (k_len - q_len) - left, i + (k_len - q_len) + right].
        `-1` means infinite bound.
        """
        if left < -1 or right < -1:
            raise ValueError(
                f"window_size must be >= -1 for each side, got ({left}, {right})."
            )
        i = torch.arange(q_len, device=device)[:, None]
        j = torch.arange(k_len, device=device)[None, :]
        center = i + (k_len - q_len)

        mask = torch.ones((q_len, k_len), dtype=torch.bool, device=device)
        if left >= 0:
            mask = mask & (j >= (center - left))
        if right >= 0:
            mask = mask & (j <= (center + right))
        return mask[None]

    @staticmethod
    def attn_func(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        dropout_p: float = 0.0,
        softmax_scale: float = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
        softcap: float = 0.0, # 0.0 means deactivated
        alibi_slopes: Optional[Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
    ):
        KernelMixin._check_kwargs(
            window_size=window_size,
            causal=causal
        )

        if alibi_slopes is not None:
            raise NotImplementedError

        if softcap != 0.:
            raise NotImplementedError

        if deterministic:
            raise NotImplementedError

        if return_attn_probs:
            raise NotImplementedError

        q = rearrange(q, "b t h d -> b h t d")
        k = rearrange(k, "b t h d -> b h t d")
        v = rearrange(v, "b t h d -> b h t d")
        assert k.size(-2) == v.size(-2)

        attn_mask = None

        if window_size != (-1, -1):
            attn_mask = Torch._right_aligned_window_mask(
                q_len=q.size(-2),
                k_len=k.size(-2),
                left=window_size[0],
                right=window_size[1],
                device=q.device,
            )

        if causal:
            # Use explicit right-aligned causal mask to keep behavior consistent with flash-attn
            # for decode/prefill mixed shapes (e.g., q_len=1, k_len>1).
            causal_mask = Torch._right_aligned_causal_mask(q.size(-2), k.size(-2), q.device)
            if attn_mask is not None:
                attn_mask = attn_mask & causal_mask
            else:
                attn_mask = causal_mask
            causal = False

        if attn_mask is not None:
            assert attn_mask.ndim == 3

        o = nn.functional.scaled_dot_product_attention(
            Torch.tensor(q),
            Torch.tensor(k),
            Torch.tensor(v),
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=causal,
            scale=softmax_scale,
            enable_gqa=q.size(1) != k.size(1)
        ).to(q.dtype)
        return rearrange(o, "b h t d -> b t h d")

    @staticmethod
    def attn_varlen_func(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: Tensor,
        max_seqlen_k: Tensor,
        dropout_p: float = 0.0,
        softmax_scale: float = None,
        causal: bool = False,
        window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
        softcap: Optional[float] = 0.0, # 0.0 means deactivated
        alibi_slopes: Optional[Tensor] = None,
        deterministic: bool = False,
        return_attn_probs: bool = False,
        block_table = None,
    ):
        raise NotImplementedError
# EOF
