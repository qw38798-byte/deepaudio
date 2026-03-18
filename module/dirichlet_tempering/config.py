from dataclasses import dataclass, field
from typing import Literal, Tuple, Callable, Optional

import torch
from torch import Tensor


@dataclass
class ADTConfig:
    num_experts: int
    strategy: Literal["std", "var", "range"] = "std"
    betas: Tuple[float, float, float] = (0.9, 0.999, 0.9)
    prior_strength: Optional[int] = None
    minka_iters: Optional[int] = None
    temperature: Literal["log1p", "log", "abslog"] = "log1p"
    use_gumbel: bool = False #! Only for top-K routing
    num_groups: int = 1

    strategy_fn: Callable[[Tensor], Tensor] = field(init=False)
    temperature_fn: Callable[[Tensor], Tensor] = field(init=False)

    n_effs: int = field(init=False)

    _eps = 1e-6
    _debias_momentum = 1e-3

    def __post_init__(self):
        match self.strategy:
            case "var":
                self.strategy_fn = lambda alpha: alpha.var(dim=-1)
            case "std":
                self.strategy_fn = lambda alpha: alpha.std(dim=-1)
            case "range":
                self.strategy_fn = lambda alpha: alpha.max(dim=-1) - alpha.min(dim=-1)

        match self.temperature:
            case "log1p":
                self.temperature_fn = lambda x: 1 + torch.log1p(x)
            case "log":
                self.temperature_fn = lambda x: 1 + torch.log(x.clamp_min(self._eps))
            case "abslog":
                self.temperature_fn = lambda x: 1 + torch.abs(torch.log(x.clamp_min(self._eps)))

        self.prior_mean = torch.ones(self.num_experts) / self.num_experts
        var = (self.num_experts - 1) / ((1 + self.num_experts) * self.num_experts ** 2)
        self.prior_var = torch.ones(self.num_experts) * var
        self.prior_log = torch.digamma(torch.tensor(1.) - torch.digamma(torch.tensor(float(self.num_experts))))
        self.prior_log = self.prior_log.expand(self.num_experts)

        if self.minka_iters is not None:
            assert self.minka_iters > 0

        assert self.num_experts % self.num_groups == 0

        self.n_effs = [2 / (1 - beta) - 1 for beta in self.betas]
# EOF