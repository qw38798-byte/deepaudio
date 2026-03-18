import math

import torch
from torch import Tensor


def sinkhorn_log(logits: Tensor, num_iters: int = 10, tau: float = 0.05):
    n = logits.shape[-1]
    Z = logits / tau
    log_marginal = torch.full(
        (n,), -math.log(n), device=logits.device, dtype=logits.dtype
    )

    u = torch.zeros(logits.shape[:-1], device=Z.device, dtype=Z.dtype)
    v = torch.zeros_like(u)

    for _ in range(num_iters):
        log_row_sum = torch.logsumexp(Z + v.unsqueeze(-2), dim=-1)
        u = log_marginal - log_row_sum

        log_col_sum = torch.logsumexp(Z + u.unsqueeze(-1), dim=-2)
        v = log_marginal - log_col_sum

    log_P = Z + u.unsqueeze(-1) + v.unsqueeze(-2)
    P = torch.exp(log_P) * n
    return P
# EOF