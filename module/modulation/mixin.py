from torch import Tensor, nn

from ..norm import NormType, Norm
from ..attention.attn import Attention


class AlignMixin:
    @staticmethod
    def create_attns_for_alignment(
        hidden_size: int,
        norm_type: NormType = NormType.LAYER,
        num_heads: int = 8,
        **attn_kwargs,
    ):
        return nn.ModuleDict({
            "norm_0": Norm(norm_type, hidden_size),
            "cross_attn_0": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
            "norm_1": Norm(norm_type, hidden_size),
            "cross_attn_1": Attention(hidden_size, num_heads=num_heads, **attn_kwargs),
        })

    def align_with_attn(
        self,
        hidden_state: Tensor,
        prompt: Tensor,
        *,
        norm_0: nn.Module,
        cross_attn_0: Attention,
        norm_1: nn.Module,
        cross_attn_1: Attention,
    ):
        """
        _summary_

        Args:
            hidden_state (Tensor): B x T1 x D

            condition (Tensor): B x T2 x D
        """
        res = hidden_state
        norm_h = norm_0(hidden_state)

        prompt, *_ = cross_attn_0.forward(
            q=norm_h,
            k=prompt,
            v=prompt,
        ) # (b, t1, d)

        hidden_state, *_ = cross_attn_1.forward(
            q=norm_1(prompt),
            k=norm_h,
            v=norm_h,
        ) # (b, t1, d)

        return hidden_state + res

    @staticmethod
    def align_without_attn(prompt: Tensor):
        if prompt.ndim == 2:
            prompt = prompt.unsqueeze(1)
        else:
            assert prompt.ndim == 3
            prompt = prompt.mean(dim=1, keepdim=True) # Pooling
        return prompt
