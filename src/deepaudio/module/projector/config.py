from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn, Tensor, Size

from .moe import MoE, Router
from .expert import ExpertType, ExpertRegistry


@dataclass
class ProjectorConfig:
    in_features: int
    out_features: int
    expert_type: ExpertType = ExpertType.FFN
    num_experts: Optional[int] = None
    top_k: Optional[int] = None
    use_adt: bool = False

    def __post_init__(self):
        self.expert_type = str(self.expert_type)

        if self.num_experts is not None:
            assert self.num_experts > self.top_k

        if self.use_adt:
            assert self.num_experts is not None


class Projector(nn.Module):
    def __init__(self, config: ProjectorConfig, **expert_kwargs):
        super().__init__()

        if config.num_experts is None:
            self._core = ExpertRegistry.create(
                config.expert_type,
                in_features=config.in_features,
                out_features=config.out_features,
                **expert_kwargs
            )
        elif config.top_k is not None:
            router = Router(
                hidden_size=config.in_features,
                num_experts=config.num_experts,
                use_adt=config.use_adt
            )

            self._core = MoE(
                in_features=config.in_features,
                out_features=config.out_features,
                expert_type=config.expert_type,
                num_experts=config.num_experts,
                top_k=config.top_k,
                router=router,
                **expert_kwargs
            )

    @classmethod
    def from_kwargs(
        cls,
        in_features: int,
        out_features: int,
        expert_type: ExpertType = ExpertType.FFN,
        num_experts: Optional[int] = None,
        top_k: Optional[int] = None,
        use_adt: bool = False,
        **expert_kwargs,
    ):
        config = ProjectorConfig(
            in_features=in_features,
            out_features=out_features,
            expert_type=expert_type,
            num_experts=num_experts,
            top_k=top_k,
            use_adt=use_adt,
        )

        return cls(config, **expert_kwargs)

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        """
        _summary_

        Args:
            x (Tensor): (batch_size, ..., in_features)

        Returns:
            Tensor: (batch_size, ..., out_features)
        """
        ...
        return self._core(x, *args, **kwargs)


class StackedProjector(nn.Module):
    def __init__(self, projector_list, extra_dims: Optional[Size] = None):
        super().__init__()
        self.layers = nn.ModuleList(projector_list)
        if extra_dims is None:
            extra_dims = (len(projector_list),)
        self.extra_dims = extra_dims

    def forward(self, x: Tensor):
        # x: B x T x D
        # return: B x T x ... x C
        x = torch.stack([layer(x) for layer in self.layers], dim=-2)
        B, T, *_, C = x.shape
        return x.view(B, T, *self.extra_dims, C)
# EOF