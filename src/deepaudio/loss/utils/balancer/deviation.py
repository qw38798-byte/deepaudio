from typing import List, Tuple

import torch
from torch import nn, Tensor


def exists(x):
    return x is not None


def ema_update(
    x: Tensor,
    y: Tensor,
    *,
    momentum: float = None,
    decay: float = None,
) -> Tensor:
    assert exists(momentum) or exists(decay)
    if decay is None:
        return x * (1 - momentum) + y * momentum
    elif momentum is None:
        return x * decay + y * (1 - decay)


class DeviationBalancer(nn.Module):
    def __init__(
        self,
        loss_names: List[str],
        warmup: int = 1000,
        betas: Tuple[float, float] = (0.9, 0.999),
        base_variance: float = 1.,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.loss_names = loss_names
        self.betas = betas
        self.base_variance = base_variance
        self.warmup = warmup
        self.eps = eps
        num_losses = len(loss_names)
        # EMA statics
        self._step = nn.Buffer(torch.tensor(0))
        self._expectation = nn.Buffer(torch.zeros(num_losses))
        self._expectation_square = nn.Buffer(torch.zeros(num_losses))
        self._deviation_expectation = nn.Buffer(torch.zeros(num_losses))
        self._deviation_expectation_square = nn.Buffer(torch.zeros(num_losses))

    @torch.no_grad()
    def ema_update(self, loss: Tensor):
        # Update EMA of loss scales
        self._expectation = ema_update(
            self._expectation,
            loss,
            decay=self.betas[0],
        )
        self._expectation_square = ema_update(
            self._expectation_square,
            loss ** 2,
            decay=self.betas[1],
        )

        # Compute absolute deviations from running averages
        deviation = (loss - self._expectation)

        self._deviation_expectation = ema_update(
            self._deviation_expectation,
            deviation,
            decay=self.betas[0],
        )
        self._deviation_expectation_square = ema_update(
            self._deviation_expectation_square,
            deviation ** 2,
            decay=self.betas[1],
        )
        self._step += 1

    @property
    def _variance(self) -> Tensor:
        return (self._expectation_square - self._expectation ** 2).clamp_min(0)

    @property
    def _deviation_variance(self) -> Tensor:
        return (self._deviation_expectation_square - self._deviation_expectation ** 2).clamp_min(0)

    @property
    def weight(self) -> Tensor:
        if self._step < self.warmup:
            logits = torch.ones_like(self._deviation_expectation)
        else:
            logits = self._deviation_expectation / (self.base_variance + self._deviation_variance.sqrt() + self.eps)
        weight = logits.softmax(dim=0)
        return weight

    def forward(self, loss: Tensor) -> Tensor:
        """
        Apply deviation-based weighting

        Computes relative deviations from EMA and uses them as weights:
        w_i = |L_i - EMA_i| / sum(|L_j - EMA_j|)

        Tasks with larger deviations (either improving fast or degrading)
        receive higher attention.

        Args:
            loss: Individual task losses, shape (K,)

        Returns:
            Deviation-weighted loss (scalar)
        """
        self.ema_update(loss)
        return (self.weight * loss).sum()

    @property
    def monitor(self):
        monitor = {}
        for i, loss_name in enumerate(self.loss_names):
            monitor[f"{loss_name}/expectation"] = self._expectation[i]
            monitor[f"{loss_name}/variance"] = self._variance[i]
            monitor[f"{loss_name}/deviation_weight"] = self.weight[i]
            monitor[f"{loss_name}/deviation_variance"] = self._deviation_variance[i]
            monitor[f"{loss_name}/deviation_expectation"] = self._deviation_expectation[i]
        return monitor
# EOF
