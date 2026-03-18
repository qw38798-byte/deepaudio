from typing import Literal, Tuple, Optional

import torch
from torch import nn, Tensor
from einops import rearrange

from .config import ADTConfig


class ADT(nn.Module):
    """
    Adaptive Dirichlet Tempering (ADT) module for load balancing in mixture-of-experts models.

    This module dynamically adjusts router temperatures based on expert utilization statistics
    to prevent expert collapse while maintaining specialization.
    """
    _eps = 1e-6
    _disabled: bool
    def __init__(
        self,
        config: ADTConfig,
    ):
        super().__init__()

        self.config = config

        means = torch.ones(config.num_experts) / config.num_experts
        # It has to be a simplex in the begining
        self._expert_means = nn.Buffer(means)
        # Make sure always bigger than means ** 2
        self._expert_means_square = nn.Buffer(means.pow(2))
        self._expert_logs = nn.Buffer(torch.zeros(config.num_experts))

        self.prior_mean = nn.Buffer(config.prior_mean.clone())
        self.prior_var = nn.Buffer(config.prior_var.clone())
        self.prior_log = nn.Buffer(config.prior_log.clone())

        self._disabled = False

    def _with_prior(self, n_eff, stats, prior):
        if self.config.prior_strength is not None:
            num = stats * n_eff + self.config.prior_strength * prior
            dom = n_eff + self.config.prior_strength
            return num / dom
        else:
            return stats

    def disable(self):
        self._disabled = True
        return self

    def enable(self):
        self._disabled = False
        return self

    @property
    def expert_means(self) -> Tensor:
        with torch.no_grad():
            return self._with_prior(self.config.n_effs[0], self._expert_means, self.prior_mean)

    @property
    def expert_vars(self):
        with torch.no_grad():
            var = self._expert_means_square - self._expert_means ** 2
            var = var.clamp_min(0)
            return self._with_prior(self.config.n_effs[1], var, self.prior_var)

    @property
    def expert_logs(self):
        with torch.no_grad():
            return self._with_prior(self.config.n_effs[2], self._expert_logs, self.prior_log)

    @property
    def alpha(self):
        with torch.no_grad():
            num: Tensor = self.expert_means * (1 - self.expert_means)
            dom = self.expert_vars + self._eps
            alpha = num / dom - 1
            if self.config.minka_iters is not None:
                # Minka will clamp alpha to (eps, +\inf)
                return refine_alpha_minka(alpha, self.expert_logs, self.config.minka_iters)
            return alpha

    @property
    def temperature(self):
        if self._disabled:
            return 1.

        with torch.no_grad():
            alpha = self.alpha
            alpha = rearrange(alpha, "(g e) -> g e", g=self.config.num_groups)
            H = self.config.strategy_fn(alpha) # g
            temperature = self.config.temperature_fn(H) # g
            return temperature.repeat_interleave(self.config.num_experts // self.config.num_groups)

    @torch.no_grad()
    def update_stats(self, logits: Tensor):
        expert_weights = logits.softmax(dim=-1)
        means = expert_weights.mean(dim=0)
        means_square = expert_weights.pow(2).mean(dim=0)
        self._expert_means = ema_update(self._expert_means, means, decay=self.config.betas[0])
        self._expert_means_square = ema_update(self._expert_means_square, means_square, decay=self.config.betas[1])
        # For Minka refinement, tracking it for latter use.
        #! It seems useless, but just in case
        if self.config.minka_iters is not None:
            log_means = expert_weights.clamp(self._eps).log().mean(dim=0)
            self._expert_logs = ema_update(self._expert_logs, log_means, decay=self.config.betas[2])

    def forward(self, logits: Tensor):
        """
        Apply adaptive temperature scaling to router logits.

        Args:
            logits: Router logits with shape (..., num_experts)

        Returns:
            Temperature-scaled expert weights with shape (..., num_experts)
        """
        if self.training:
            self.update_stats(logits)

        if self.training and self.config.use_gumbel:
            weights = nn.functional.gumbel_softmax(logits, tau=self.temperature, dim=-1)
        else:
            weights = (logits / self.temperature).softmax(dim=-1)

        return weights

    @property
    def monitor(self):
        """
        Monitoring metrics for visualization and debugging.

        Returns:
            Dictionary containing expert means, variances, alpha values, and temperature
        """
        return {
            "expert_means": self.expert_means,
            "expert_vars": self.expert_vars,
            "alpha": self.alpha,
            "temperature": self.temperature.max(),
        }

    @classmethod
    def from_kwargs(
        cls,
        num_experts: int,
        strategy: Literal["std", "var", "range"] = "std",
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.9),
        prior_strength: Optional[int] = None,
        minka_iters: Optional[int] = None,
        temperature: Literal["log1p", "log", "abslog"] = "log1p",
        use_gumbel: bool = False, #! Only for top-K routing
        num_groups: int = 1,
        **kwargs
    ):
        config = ADTConfig(
            num_experts=num_experts,
            strategy=strategy,
            betas=betas,
            prior_strength=prior_strength,
            minka_iters=minka_iters,
            temperature=temperature,
            use_gumbel=use_gumbel,
            num_groups=num_groups,
            **kwargs
        )
        return cls(config)


def refine_alpha_minka(
    alpha: Tensor,
    log_mean: Tensor,
    num_iters: int=2,
    eps: float = 1e-3,
):
    alpha = alpha.clamp_min(eps)

    for _ in range(num_iters):
        alpha_0 = sum(alpha)

        psi_alpha = torch.digamma(alpha)
        phi_alpha_0 = torch.digamma(alpha_0)
        E_log_theta = psi_alpha - phi_alpha_0

        trigamma_alpha = torch.polygamma(1, alpha)
        trigamma_alpha_0 = torch.polygamma(1, alpha_0)

        numerator = log_mean - E_log_theta
        denominator = trigamma_alpha - trigamma_alpha_0

        denominator = torch.clamp(denominator, min=eps)

        alpha = alpha + numerator / denominator
        alpha = alpha.clamp_min(eps)

    return alpha


def ema_update(
    x: Tensor,
    y: Tensor,
    *,
    momentum: float = None,
    decay: float = None,
):
    if decay is None:
        return x * (1 - momentum) + y * momentum
    elif momentum is None:
        return x * decay + y * (1 - decay)
    else:
        raise ValueError("One of momentum or decay must be specified.")
# EOF