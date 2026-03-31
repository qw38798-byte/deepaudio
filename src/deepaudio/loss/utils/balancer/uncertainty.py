from typing import List

import torch
from torch import nn, Tensor


class UncertaintyBalancer(nn.Module):
    """ Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics

    Paper: https://arxiv.org/abs/1705.07115
    """
    def __init__(
        self,
        loss_names: List[str],
        normalized: bool = True
    ):
        super().__init__()
        self.loss_names = loss_names
        self.normalized = normalized
        self.log_var = nn.Parameter(torch.zeros(len(self.loss_names)))

    @property
    def _weight(self):
        return torch.exp(-self.log_var)

    @property
    def weight(self) -> Tensor:
        """
        Get uncertainty-based weights: 1 / (σ² + eps) = 1 / (exp(log_var) + eps)

        Returns:
            Tensor of shape (K,) with uncertainty weights
        """
        if self.normalized:
            return self._weight / self._normalize_factor
        else:
            return self._weight

    @property
    def _normalize_factor(self):
        with torch.no_grad():
            return self._weight.detach().sum()

    @property
    def _sum_log_var(self):
        if self.normalized:
            return self.log_var.sum() /self._normalize_factor
        else:
            return self.log_var.sum()

    def forward(self, loss: Tensor) -> Tensor:
        """ Paper: https://arxiv.org/abs/1705.07115

        For a task with uncertainty σ², the weighted loss is:
        L_weighted = L / σ² + log(σ²)

        The log(σ²) term prevents σ² from going to infinity.
        We parameterize σ² = exp(log_var) for numerical stability.
        """
        loss = (loss * self.weight).sum()
        return loss + self._sum_log_var

    @property
    def monitor(self):
        return {
            f"{loss_name}/uncertainty_weight": self.weight[i]
            for i, loss_name in enumerate(self.loss_names)
        }
# EOF
