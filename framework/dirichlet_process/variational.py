import torch
from torch import nn, Tensor, distributions as D, Size
from torch.nn.functional import softplus


class VariationalDirichletProcess(nn.Module):
    def __init__(
        self,
        num_components: int,
        event_shape: Size,
        alpha: float = 1.,
        learnable: bool = False,
    ):
        super().__init__()

        if alpha is not None:
            self._alpha = alpha
        else:
            assert learnable
            # softplus(0.5413) approximates 1
            self._alpha_a = nn.Parameter(torch.ones(1) * 0.5413)
            self._alpha_b = nn.Parameter(torch.ones(1) * 0.5413)

        if learnable:
            self._mean = nn.Parameter(torch.zeros(num_components, *event_shape))
            self._std_logits = nn.Parameter(torch.ones(num_components, *event_shape) * 0.5413)
        else:
            self._mean = nn.Buffer(torch.zeros(num_components, *event_shape))
            self._std_logits = nn.Buffer(torch.ones(num_components, *event_shape))

        self.stick_breaking = D.transforms.StickBreakingTransform()

        self.num_components = num_components
        self.event_shape = event_shape
        self.learnable = learnable

    @property
    def alpha(self):
        if self.learnable:
            return self._alpha
        else:
            return D.Gamma(softplus(self._alpha_a), softplus(self._alpha_b)).rsample()

    @property
    def mean(self):
        return self._mean

    @property
    def std(self):
        if self.learnable:
            return softplus(self._std_logits)
        else:
            return self._std_logits

    def compute_loss(
        self,
        alpha_a: Tensor,
        alpha_b: Tensor,
        mean: Tensor,
        std: Tensor,
    ):
        q_v = D.Beta(alpha_a, alpha_b)
        p_v = D.Beta(1, self.alpha)
        kl_v = D.kl_divergence(q_v, p_v)

        v = q_v.rsample() # (B, K - 1)
        weight = self.stick_breaking(v) # (B, K)

        kl_comp = D.kl_divergence(
            D.Independent(
                D.Normal(mean, std), reinterpreted_batch_ndims=len(self.event_shape)
            ),
            D.Independent(
                D.Normal(self.mean, self.std), reinterpreted_batch_ndims=len(self.event_shape)
            ),
        ) # B K
        kl_comp = (weight * kl_comp).sum(dim=-1).mean()

        return kl_v + kl_comp
