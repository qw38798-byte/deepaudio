from typing import Optional

from torch import nn, Tensor

from ..act import ActType, Act
from ..dynamic_linear import DynamicLinear

from .mixin import AlignMixin


class HyperModulation(nn.Module, AlignMixin):
    """
    Hyper-modulation block.

    Uses a router prompted on `prompt` to generate per-sample expert weights,
    applies a dynamic linear transform to `hidden_state`, then applies normalization,
    activation, and a final linear projection.
    """
    def __init__(
        self,
        hidden_size: int,
        num_experts: Optional[int] = None,
        use_attention: bool = False,
        *,
        router = None,
        **attn_kwargs,
    ):
        super().__init__()

        assert not (router is None and num_experts is None)
        self.cond_proj = nn.LazyLinear(hidden_size)

        if use_attention:
            self.aligner = self.create_attns_for_alignment(
                hidden_size=hidden_size,
                **attn_kwargs
            )
        else:
            self.aligner = None

        self.dynamic_linear = DynamicLinear(
            in_features=hidden_size,
            out_features=hidden_size,
            num_experts=num_experts,
            router=router,
        )

        self.out_proj = nn.Sequential(
            Act(ActType.SILU),
            nn.Linear(hidden_size, hidden_size)
        )

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor,
    ):
        """
        Modulate `hidden_state` with weights routed from `prompt` (Norm -> DynamicLinear -> Act -> Linear).

        Args:
            hidden_state (Tensor): (b, t, d)

            prompt (Tensor): (b, [t], d)

        Returns:
            Tensor: Modulated features (b, t, d)
        """
        prompt = self.cond_proj(prompt)
        if self.aligner is not None:
            prompt = self.align_with_attn(hidden_state, prompt, **self.aligner)
            assert hidden_state.ndim == 3
            b, t, d = hidden_state.shape
            prompt_flat = prompt.reshape(b * t, d)
            attn_weights = self.dynamic_linear.router(prompt_flat) # (b*t, e)
            hidden_state_flat = hidden_state.reshape(b * t, d)
            hidden_state = self.dynamic_linear.manual_forward(hidden_state_flat, attn_weights)
            hidden_state = hidden_state.reshape(b, t, d)
        else:
            prompt = self.align_without_attn(prompt)
            attn_weights = self.dynamic_linear.router(prompt) # (b, e)
            hidden_state = self.dynamic_linear.manual_forward(hidden_state, attn_weights) # (b, ..., d)
        return self.out_proj(hidden_state)
# EOF
