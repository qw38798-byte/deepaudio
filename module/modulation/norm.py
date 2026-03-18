from typing import List, Dict, Literal

from torch import nn, Tensor

from ..projector import Projector
from .mixin import AlignMixin


class AdaNorm(nn.Module, AlignMixin):
    def __init__(
        self,
        hidden_size: int,
        num_param_sets: int,
        use_attention: bool = False,
        return_gate: bool = False,
        **attn_kwargs
    ):
        super().__init__()

        self.return_gate = return_gate
        self.num_params_sets = num_param_sets

        if use_attention:
            self.aligner = self.create_attns_for_alignment(
                hidden_size=hidden_size,
                **attn_kwargs
            )
        else:
            self.aligner = None

        self.proj = Projector.from_kwargs(
            in_features=hidden_size,
            out_features=hidden_size * (3 if return_gate else 2) * num_param_sets
        )

        _zero_init(self.proj)

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor
    ) -> List[Dict[Literal["scale", "shift", "gate"], Tensor]]:
        if hidden_state.ndim != 3:
            raise ValueError(
                f"`hidden_state` must be (batch_size, time_steps, hidden_size), got {hidden_state.shape}"
            )

        if self.aligner is not None:
            prompt = self.align_with_attn(hidden_state, prompt, **self.aligner)
        else:
            prompt = self.align_without_attn(prompt).expand_as(hidden_state)

        outputs: Tensor = self.proj(prompt) #
        outputs = outputs.chunk(self.num_params_sets, dim=-1)

        results = []

        for output in outputs:
            if self.return_gate:
                scale, shift, gate = output.chunk(3, dim=-1)
            else:
                scale, shift = output.chunk(2, dim=-1)
                gate = None

            results.append({
                "scale": 1 + scale,
                "shift": shift,
                "gate": gate
            })

        return results


def _zero_init(module: nn.Module):
    for param in module.parameters():
        param.data.zero_()
# EOF