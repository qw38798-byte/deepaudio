import torch
from torch import nn, Tensor
from einops import rearrange

from ..expert import ExpertRegistry, ExpertType
from .router import Router


class MoE(nn.Module):
    """
    Mixture of Experts (MoE) layer implementation.

    This class implements a learnable gating mechanism that dynamically routes input tokens
    to multiple expert networks. Each expert is an independent Feed-Forward Network (FFN).
    The model uses a Top-K selection strategy to balance performance and computational efficiency.

    The MoE layer replaces traditional FFN layers in transformer architectures, allowing
    the model to scale parameters while keeping computation cost roughly constant by
    activating only a subset of experts for each input.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        expert_type: ExpertType = ExpertType.FFN,
        num_experts: int = 32,
        top_k: int = 2,
        router: Router = None,
        **expert_kwargs
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k

        if router is None:
            router = Router(
                hidden_size=in_features,
                num_experts=num_experts
            )

        self.router = router

        self.expert_list = nn.ModuleList([
            ExpertRegistry.create(
                expert_type,
                in_features=in_features,
                out_features=out_features,
                **expert_kwargs
            )
        ])

        self.expert_counts = nn.Buffer(torch.zeros(num_experts))
        self.total_tokens = nn.Buffer(torch.tensor(1.))

    def forward(self, x: Tensor) -> Tensor:
        extra_shape = x.size()[:-1]
        x_flat = rearrange(x, "... d -> (...) d")
        batch_size, _ = x_flat.shape

        probs = self.router(x_flat)

        # Top-k expert selection
        topk_probs, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        renormalized_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Create expert mask and weighted outputs
        expert_mask = torch.zeros(
            batch_size, self.num_experts,
            device=x.device, dtype=torch.bool
        )
        expert_mask.scatter_(1, topk_indices, True)

        weights_matrix = torch.zeros(
            batch_size, self.num_experts,
            device=x.device
        )
        weights_matrix.scatter_(1, topk_indices, renormalized_weights)

        # Update expert statistics during training
        if self.training:
            with torch.no_grad():
                flat_indices = topk_indices.flatten()
                unique_experts, counts = torch.unique(flat_indices, return_counts=True)
                self.expert_counts.index_add_(0, unique_experts, counts.float())
                self.total_tokens += flat_indices.numel()

        # Initialize output tensor
        final_output = torch.zeros(batch_size, self.out_features, device=x.device, dtype=x.dtype)

        # Process each expert
        for expert_idx in range(self.num_experts):
            token_mask = expert_mask[:, expert_idx]

            if not token_mask.any():
                continue

            expert_weights = weights_matrix[token_mask, expert_idx].unsqueeze(1)
            expert_input = x_flat[token_mask]
            expert_output = self.expert_list[expert_idx](expert_input)

            final_output[token_mask] += expert_weights * expert_output

        return final_output.view(*extra_shape, -1)

    @property
    def monitor(self):
        return {
            "expert_usage": self.expert_counts / (self.total_tokens + 1e-6)
        }
# EOF