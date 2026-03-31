from typing import Tuple, Optional

from flash_attn import flash_attn_varlen_func, flash_attn_func
from torch import Tensor

from deepaudio.module.attention.protocol import Kernel

from .mixin import KernelMixin


class Flash(KernelMixin, Kernel):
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
    ) -> Tensor:
        KernelMixin._check_kwargs(
            window_size=window_size,
            causal=causal
        )

        if alibi_slopes is not None:
            alibi_slopes = alibi_slopes.float()

        return flash_attn_func(
            Flash.tensor(q),
            Flash.tensor(k),
            Flash.tensor(v),
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        ).to(q.dtype)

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
    ) -> Tensor:
        if alibi_slopes is not None:
            alibi_slopes = alibi_slopes.float()

        return flash_attn_varlen_func(
            Flash.tensor(q),
            Flash.tensor(k),
            Flash.tensor(v),
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
        ).to(q.dtype)
# EOF