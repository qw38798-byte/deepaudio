from typing import Dict

from torch import Tensor, nn

from .types import AlignMode

from ..norm import NormType, Norm
from ..attention.attn import Attention


class AttnAlignModules(nn.ModuleDict):
    """
    Container for cross-attention alignment modules.

    Provides property access for better type hints and IDE support.
    Automatically registers all child modules.
    """

    def __init__(self, modules: Dict[str, nn.Module]):
        super().__init__(modules)

    @property
    def norm_q(self) -> nn.Module:
        """Normalization for query."""
        return self["norm_q"]

    @property
    def cross_q_to_k(self) -> Attention:
        """Cross-attention from query to condition."""
        return self["cross_q_to_k"]

    @property
    def norm_k(self) -> nn.Module:
        """Normalization for condition."""
        return self["norm_k"]

    @property
    def cross_k_to_q(self) -> Attention:
        """Cross-attention from condition to query."""
        return self["cross_k_to_q"]


class AttnAlignMixin:
    """Cross-attention based condition alignment for condition injection."""

    @staticmethod
    def create_align_modules(
        hidden_size: int,
        norm_type: NormType = NormType.LAYER,
        num_heads: int = 8,
        **attn_kwargs,
    ) -> AttnAlignModules:
        """
        Build cross-attention modules for condition alignment.

        Args:
            hidden_size: Hidden dimension
            norm_type: Normalization type
            num_heads: Number of attention heads
            **attn_kwargs: Additional arguments for Attention

        Returns:
            AttnAlignModules with: norm_q, cross_q_to_k, norm_k, cross_k_to_q
        """
        return AttnAlignModules({
            "norm_q": Norm(norm_type, hidden_size),
            "cross_q_to_k": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
            "norm_k": Norm(norm_type, hidden_size),
            "cross_k_to_q": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
        })

    def cond_to_query(
        self,
        query: Tensor,
        condition: Tensor,
        *,
        modules: AttnAlignModules,
    ) -> Tensor:
        """
        Align condition to query sequence length using bidirectional cross-attention.

        Process:
            1. Query → Condition: retrieve relevant condition info
            2. Condition → Query: refine with query info
            3. Residual connection

        Args:
            query: Query sequence (B, T_q, D)
            condition: Condition sequence (B, T_c, D)
            norm_q: Normalization for query
            cross_q_to_k: Cross-attn from query to condition
            norm_k: Normalization for condition
            cross_k_to_q: Cross-attn from condition to query

        Returns:
            Aligned query with residual connection (B, T_q, D)
        """
        # Query → Condition: retrieve relevant condition info
        query_norm = modules.norm_q(query)
        condition_enhanced, *_ = modules.cross_q_to_k.forward(
            q=query_norm,
            k=condition,
            v=condition,
        )

        # Condition → Query: refine with query info
        condition_norm = modules.norm_k(condition_enhanced)
        query_aligned, *_ = modules.cross_k_to_q.forward(
            q=condition_norm,
            k=query_norm,
            v=query_norm,
        )

        return query_aligned

    @staticmethod
    def pool(condition: Tensor) -> Tensor:
        """
        Pool condition to single timestep for non-sequential alignment.

        Args:
            condition: (B, D) or (B, T, D)

        Returns:
            Pooled condition (B, 1, D)
        """
        if condition.ndim == 2:
            return condition.unsqueeze(1)
        assert condition.ndim == 3
        return condition.mean(dim=1, keepdim=True)


class AlignMixin:
    # _align_mode: AlignMode = None

    def create_align_modules(
        self,
        *args,
        align_mode: AlignMode,
        **kwargs
    ):
        # if self._align_mode is None:
        #     self.align_mode = align_mode
        # else:
        #     if self.align_mode != align_mode:
        #         raise ValueError(f"Align mode mismatch: {self._align_mode} != {align_mode}")
        match align_mode:
            case AlignMode.ATTN:
                return AttnAlignMixin.create_align_modules(*args, **kwargs)
            case _:
                raise NotImplementedError

    def cond_to_query(
        self,
        query: Tensor, # b t d
        condition: Tensor, # b * d
        *,
        modules: nn.Module,
        align_mode: AlignMode,
    ):
        if condition.ndim == 2:
            condition = condition.unsqueeze(1)
            return

        match align_mode:
            case AlignMode.ATTN:
                return AttnAlignMixin.cond_to_query(query, condition, modules=modules)
            case _:
                raise NotImplementedError

    # @property
    # def align_mode(self):
    #     return self._align_mode

    # @align_mode.setter
    # def align_mode(self, align_mode):
    #    self._align_mode = align_mode
