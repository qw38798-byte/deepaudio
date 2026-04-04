from torch import nn, Tensor

from .mixin import AttnAlignMixin
from .types import AlignMode

from ..norm import NormType, Norm
from ..projector import Projector


class FiLM(nn.Module, AttnAlignMixin):
    """ Origin: https://arxiv.org/abs/1709.07871
    
    FiLM variant with two enhancements over the standard formulation:
    - Optional cross-attention conditioning (when `use_attention=True`).
    - Extra gated residual scale via `alpha` (output = (Norm(x) * (tanh(gamma)+1) + beta) * tanh(alpha)).
    """
    def __init__(
        self,
        hidden_size: int,
        norm_type: NormType = NormType.LAYER,
        align_mode: AlignMode = AlignMode.ATTN,
        **align_kwargs,
    ):
        super().__init__()

        self.cond_proj = nn.LazyLinear(hidden_size)

        self.align_modules = self.create_align_modules(
            hidden_size=hidden_size,
            **align_kwargs,
        )

        self.out_proj = Projector.from_kwargs(
            in_features=hidden_size,
            out_features=hidden_size * 2
        )
        self.norm = Norm(norm_type, hidden_size)

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor,
    ):
        """
        Apply FiLM-style modulation with optional cross-attention conditioning.

        Args:
            hidden_state (Tensor): (b, t, d)
            condition (Tensor): (b, [t], d). If 2D, broadcast; if 3D and no attention, mean-pool.

        Returns:
            Tensor: Modulated features (b, t, d)
        """
        prompt = self.cond_proj(prompt)

        if self.aligner is not None:
            prompt = self.align_with_attn(
                hidden_state, prompt, **self.aligner,
            ) # (b, t, d)
        else:
            prompt = self.align_without_attn(prompt)

        beta, gamma = self.out_proj.forward(prompt).chunk(2, dim=-1)
        # (n, t, d_hidden)
        norm_x = self.norm(hidden_state)

        scale = gamma.tanh() + 1
        shift = beta
        x = norm_x * scale + shift
        return x
# EOF
