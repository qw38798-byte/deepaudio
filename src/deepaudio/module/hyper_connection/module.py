import math

import torch
from torch import Tensor, nn as nn
from torch.nn import functional as F
from einops import rearrange, repeat, reduce

from deepaudio.module.projector import FFN

from .utils import sinkhorn_log
from ..norm import NormType, Norm


def _add_leading_dim(x: Tensor, n: int) -> torch.Tensor:
    return x[(None,) * n]



class HyperConnection(nn.Module):
    """ Paper: https://arxiv.org/pdf/2409.19606
    
    Wrap a sub-module with Hyper-Connection (HC) routing.

    The wrapper supports two modes:
    - Trivial mode (`expansion_rate is None`): regular residual path.
    - HC mode (`expansion_rate > 1`): width/depth routing over expanded streams.
    """
    def __init__(
        self,
        module: nn.Module,
        hidden_size: int = None,
        expansion_rate: int | None = None,  # N
        dynamic: bool = False,
        norm_type: NormType = NormType.RMS,
        *,
        # mHC: https://arxiv.org/abs/2512.24880
        manifold_constrained: bool = True,
    ):
        """
        Args:
            module: Wrapped sub-layer.
            expansion_rate: Number of HC streams `N`. Use `None` to disable HC.
            dynamic: Enable dynamic HC (input-dependent WC/B perturbation).
            hidden_size: Required when `dynamic=True`.
            manifold_constrained: Use Sinkhorn normalization for `A_r`.
            norm_type: Norm used by dynamic HC branch.
        """
        super().__init__()

        if expansion_rate is not None and expansion_rate <= 1:
            raise ValueError(
                f"`expansion_rate` must be greater than 1, got {expansion_rate}."
            )

        self.module = module
        self.expansion_rate = expansion_rate
        self.hidden_size = hidden_size
        self.norm_type = norm_type
        self.dynamic = dynamic
        self.manifold_constrained = manifold_constrained

        self.HC_logits = None
        self.norm = None
        self.WC_proj = None
        self.WC_scale = None
        self.B_proj = None
        self.B_scale = None

        if not self.trivial:
            self.reset_parameter()

    @torch.no_grad()
    def reset_parameter(self):
        """Initialize HC parameters and optional dynamic branch parameters."""
        self.HC_logits = nn.Parameter(
            torch.empty((self.expansion_rate + 1, self.expansion_rate + 1)).fill_(-16.)
        )

        idx = torch.randint(
            low=1,
            high=self.expansion_rate + 1,
            size=(1,),
            device=self.HC_logits.device,
        )
        self.HC_logits[idx, 0] = 0
        self.HC_logits.fill_diagonal_(0.)

        if self.dynamic:
            if self.hidden_size is None:
                raise ValueError(
                    "`hidden_size` must be set when dynamic=True."
                )
            if self.norm_type is None:
                raise ValueError(
                    "`norm_type` must be set when dynamic=True."
                )
            self.norm = Norm(self.norm_type, self.hidden_size)
            self.WC_proj = nn.Parameter(torch.randn(self.hidden_size, self.expansion_rate + 1))
            nn.init.xavier_normal_(self.WC_proj)
            self.WC_scale = nn.Parameter(torch.ones(2,) * 1e-2)
            self.B_proj = nn.Parameter(torch.randn(self.hidden_size,) / math.sqrt(self.hidden_size))
            self.B_scale = nn.Parameter(torch.ones(1,) * 1e-2)

    @property
    def trivial(self):
        return self.expansion_rate is None

    @property
    def B(self):
        """
        (N,)
        """
        # We multiply it by expansion_rate to keep the same scale.
        return torch.softmax(self.HC_logits[0, 1:], dim=0) * self.expansion_rate

    @property
    def A_m(self):
        """
        (N,)
        """
        return torch.softmax(self.HC_logits[1:, 0], dim=0)

    @property
    def A_r(self):
        """
        (N, N)
        """
        logits = self.HC_logits[1:, 1:]
        if self.manifold_constrained:
            return sinkhorn_log(logits)
        else:
            return torch.softmax(logits, dim=-1)

    @property
    def WC(self):
        """
        (N, N + 1)
        """
        return torch.cat([self.A_m[:, None], self.A_r], dim=1)

    @property
    def HC(self):
        B = self.B
        first_row = torch.cat([torch.zeros(1, device=B.device), B])[None]  # (1, N + 1)
        return torch.cat([first_row, self.WC], dim=0)

    def width_connection(self, H: Tensor):
        """
        Apply HC width routing.

        Args:
            H: Expanded hidden states with shape `(..., N, D)`.

        Returns:
            layer_input: Routed main stream input `(..., D)`.
            hyper_hidden: Residual HC streams `(..., N, D)`.
            beta: Depth routing coefficients `(..., N)`.
        """
        if self.trivial:
            raise ValueError("width_connection is not available when expansion_rate is None")
        # H: (..., N, D)
        if self.dynamic:
            h_norm = self.norm(H) # h_bar

        if self.dynamic:
            WC = h_norm @ self.WC_proj # (..., N, N + 1)
            WC = F.tanh(WC)
            H_pre = WC[..., 0] * self.WC_scale[0] # (..., N)
            H_res = WC[..., 1:] * self.WC_scale[1] # (..., N, N)
            WC = torch.cat([H_pre[..., None], H_res], dim=-1)
            WC = WC + _add_leading_dim(self.WC, H.ndim - 2)
        else:
            WC = _add_leading_dim(self.WC, H.ndim - 2)

        # WC: (..., N, N + 1)
        H = WC.transpose(-1, -2) @ H # (..., N + 1, D)

        if self.dynamic:
            beta = h_norm @ self.B_proj # (..., N)
            beta = F.tanh(beta)
            beta = beta * self.B_scale
            beta = beta + _add_leading_dim(self.B, H.ndim - 2)
        else:
            beta = _add_leading_dim(self.B, H.ndim - 2) # (..., N)

        layer_input = H[..., 0, :] # h_0: (..., D)
        hyper_hidden = H[..., 1:, :]
        return layer_input, hyper_hidden, beta

    def depth_connection(
        self,
        hyper_hidden: Tensor,
        layer_out: Tensor,
        beta: Tensor,
    ):
        """
        Apply HC depth update on residual streams.

        Args:
            hyper_hidden: HC residual streams `(..., N, D)`.
            layer_out: Wrapped module output `(..., D)`.
            beta: Per-stream merge coefficients `(..., N)`.
        """
        if self.trivial:
            raise ValueError("depth_connection is not available when expansion_rate is None")
        return hyper_hidden + layer_out.unsqueeze(-2) * beta.unsqueeze(-1)

    def _fallback(
        self,
        H: Tensor,
        *args,
        **kwargs
    ):
        """Residual fallback path used when `expansion_rate is None`."""
        layer_output = self.module(H, *args, **kwargs)
        if not isinstance(layer_output, tuple):
            return layer_output + H
        else:
            layer_output, *other_outputs = layer_output
            return layer_output + H, *other_outputs

    def forward(
        self,
        H: Tensor,
        *args,
        **kwargs
    ):
        """
        Forward pass for HC wrapper.

        Args:
            H: Input hidden states. In HC mode, expected shape is `(B*N, ..., C)`.
            *args/**kwargs: Forward arguments passed to wrapped `module`.

        Returns:
            Tensor or tuple: same return structure as wrapped module, with HC merged output.
        """
        if self.trivial:
            return self._fallback(H, *args, **kwargs)

        H = rearrange(H, "(b n) ... c -> b ... n c", n=self.expansion_rate)

        layer_input, hyper_hidden, beta = self.width_connection(H)
        layer_output = self.module(layer_input, *args, **kwargs)

        if not isinstance(layer_output, tuple):
            H = self.depth_connection(hyper_hidden, layer_output, beta)
            return rearrange(H, "b ... n c -> (b n) ... c")
        else:
            layer_output, *other_outputs = layer_output
            H = self.depth_connection(hyper_hidden, layer_output, beta)
            return rearrange(H, "b ... n c -> (b n) ... c"), *other_outputs

    @staticmethod
    def expand(x: Tensor, expansion_rate: int):
        """Tile batch dimension by `expansion_rate`: `(b, ...) -> (b*n, ...)`."""
        if expansion_rate is not None and x is not None:
            x = repeat(x, "b ... -> (b n) ...", n=expansion_rate)
        return x

    @staticmethod
    def reduce(x: Tensor, expansion_rate: int):
        """Inverse of `expand` with mean reduction over HC streams."""
        if expansion_rate is not None and x is not None:
            x = rearrange(x, "(b n) ... c -> b n ... c", n=expansion_rate)
            return reduce(x, "b n ... c -> b ... c", "mean")
        else:
            return x
# EOF