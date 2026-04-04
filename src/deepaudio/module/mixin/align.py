from dataclasses import dataclass
from typing import Literal

from torch import Tensor, nn

from ..norm import NormType, Norm
from ..attention.attn import Attention


AttnAlign = dict[
    Literal["norm_q", "cross_q_to_k", "norm_k", "cross_k_to_q"], nn.Module
]


class AttnAlignMixin:
    """Cross-attention alignment for sequence-to-sequence conditioning."""

    @staticmethod
    def build_cross_attn(
        hidden_size: int,
        norm_type: NormType = NormType.LAYER,
        num_heads: int = 8,
        **attn_kwargs,
    ) -> nn.ModuleDict | AttnAlign:
        """
        Build cross-attention modules for bidirectional alignment.

        Args:
            hidden_size: Hidden dimension
            norm_type: Normalization type
            num_heads: Number of attention heads
            **attn_kwargs: Additional arguments for Attention

        Returns:
            ModuleDict with: norm_q, cross_q_to_k, norm_k, cross_k_to_q
        """
        return nn.ModuleDict({
            "norm_q": Norm(norm_type, hidden_size),
            "cross_q_to_k": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
            "norm_k": Norm(norm_type, hidden_size),
            "cross_k_to_q": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
        })

    def cond_to_query(
        self,
        query: Tensor,
        context: Tensor,
        *,
        norm_q: nn.Module,
        cross_q_to_k: Attention,
        norm_k: nn.Module,
        cross_k_to_q: Attention,
    ) -> Tensor:
        """
        Bidirectional cross-attention alignment.

        Process:
            1. Query attends to Context (retrieve relevant info)
            2. Context attends to Query (refine with query info)
            3. Residual connection

        Args:
            query: Query sequence (B, T_q, D)
            context: Context sequence (B, T_c, D)
            norm_q: Normalization module for query
            cross_q_to_k: Cross-attn from query to context
            norm_k: Normalization module for context
            cross_k_to_q: Cross-attn from context to query

        Returns:
            Aligned query with residual connection (B, T_q, D)
        """
        residual = query

        # Query → Context: retrieve relevant context info
        query_norm = norm_q(query)
        context_enhanced, *_ = cross_q_to_k.forward(
            q=query_norm,
            k=context,
            v=context,
        )

        # Context → Query: refine with query info
        context_norm = norm_k(context_enhanced)
        query_aligned, *_ = cross_k_to_q.forward(
            q=context_norm,
            k=query_norm,
            v=query_norm,
        )

        return query_aligned + residual
