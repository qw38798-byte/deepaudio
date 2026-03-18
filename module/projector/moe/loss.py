import torch
from torch import Tensor


def gshard_loss(
    gate_probs: Tensor, # (N, num_experts)
    top_k_indices: Tensor, # (N, 2)
    alpha: float = 1e-2
):
    """ GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding

    Paper: https://arxiv.org/pdf/2006.16668
    """
    num_experts = gate_probs.shape[-1]

    prob_mean = gate_probs.mean(dim=0)  # [num_experts]

    expert_mask = torch.zeros_like(gate_probs)
    expert_mask.scatter_(1, top_k_indices, 1.0)
    fraction_mean = expert_mask.mean(dim=0)  # [num_experts]

    # Load balancing loss: alpha * num_experts * sum(P(x) * f(x))
    load_loss = alpha * num_experts * torch.sum(prob_mean * fraction_mean)

    return load_loss
# EOF