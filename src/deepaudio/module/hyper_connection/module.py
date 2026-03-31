import math
from typing import Optional

import torch
from torch import Tensor, nn as nn
from torch.nn import functional as F
from einops import rearrange, repeat, reduce

from .utils import sinkhorn_log
from ..norm import NormType, Norm


def _add_leading_dim(x: Tensor, n: int) -> torch.Tensor:
    return x[(None,) * n]


# https://arxiv.org/pdf/2409.19606
class HyperConnection(nn.Module):
    """
    Wrap a sub-module with Hyper-Connection (HC) routing.

    The wrapper supports two modes:
    - Trivial mode (`expansion_rate is None`): regular residual path.
    - HC mode (`expansion_rate > 1`): width/depth routing over expanded streams.

    Optional external modulation is supported via:
    - `scale` / `shift`: applied on the pre-normed layer input.
    - `gate`: applied on the layer output before residual merge.
    """
    def __init__(
        self,
        module: nn.Module,
        expansion_rate: int, # n
        dynamic: bool = False,
        *,
        hidden_size: int = None,
        # mHC: https://arxiv.org/abs/2512.24880
        manifold_constrained: bool = True,
        norm_type: NormType = NormType.RMS,
        prenorm: Optional[nn.Module] = None,
    ):
        """
        Args:
            module: Wrapped sub-layer.
            expansion_rate: Number of HC streams `n`. Use `None` to disable HC.
            dynamic: Enable dynamic HC (input-dependent WC/B perturbation).
            hidden_size: Required when `dynamic=True`.
            manifold_constrained: Use Sinkhorn normalization for `A_r`.
            norm_type: Norm used by dynamic HC branch.
            prenorm: Optional prenorm applied before wrapped module.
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

        self.prenorm = prenorm
        self.prenorm_is_unlearnable = self._check_prenorm_is_unlearnable()

        if not self.is_trivial:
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
    def is_trivial(self):
        return self.expansion_rate is None

    @property
    def B(self):
        """
        (n,)
        """
        # We multiply it by expansion_rate to keep the same scale.
        return torch.softmax(self.HC_logits[0, 1:], dim=0) * self.expansion_rate

    @property
    def A_m(self):
        """
        (n,)
        """
        return torch.softmax(self.HC_logits[1:, 0], dim=0)

    @property
    def A_r(self):
        """
        (n, n)
        """
        logits = self.HC_logits[1:, 1:]
        if self.manifold_constrained:
            return sinkhorn_log(logits)
        else:
            return torch.softmax(logits, dim=-1)

    @property
    def WC(self):
        """
        (n, n + 1)
        """
        return torch.cat([self.A_m[:, None], self.A_r], dim=1)

    @property
    def HC(self):
        B = self.B
        firtst_row = torch.cat([torch.zeros(1, device=B.device), B])[None] # (1, n + 1)
        return torch.cat([firtst_row, self.WC], dim=0)

    def width_connection(self, H: Tensor):
        """
        Apply HC width routing.

        Args:
            H: Expanded hidden states with shape `(..., n, d)`.

        Returns:
            layer_input: Routed main stream input `(..., d)`.
            hyper_hidden: Residual HC streams `(..., n, d)`.
            beta: Depth routing coefficients `(..., n)`.
        """
        if self.is_trivial:
            raise ValueError("width_connection is not available when expansion_rate is None")
        # H: (..., n, d)
        if self.dynamic:
            h_norm = self.norm(H) # h_bar

        if self.dynamic:
            WC = h_norm @ self.WC_proj # (..., n, n + 1)
            WC = F.tanh(WC)
            H_pre = WC[..., 0] * self.WC_scale[0] # (..., n)
            H_res = WC[..., 1:] * self.WC_scale[1] # (..., n, n)
            WC = torch.cat([H_pre[..., None], H_res], dim=-1)
            WC = WC + _add_leading_dim(self.WC, H.ndim - 2)
        else:
            WC = _add_leading_dim(self.WC, H.ndim - 2)

        # WC: (..., n, n + 1)
        H = WC.transpose(-1, -2) @ H # (..., n + 1, d)

        if self.dynamic:
            beta = h_norm @ self.B_proj # (..., n)
            beta = F.tanh(beta)
            beta = beta * self.B_scale
            beta = beta + _add_leading_dim(self.B, H.ndim - 2)
        else:
            beta = _add_leading_dim(self.B, H.ndim - 2) # (..., n)

        layer_input = H[..., 0, :] # h_0: (..., d)
        hyper_hidden = H[..., 1:, :]
        return layer_input, hyper_hidden, beta

    def depth_connection(
        self, hyper_hidden: Tensor,
        layer_out: Tensor,
        beta: Tensor,
        *,
        gate: Tensor | float | int | None = None
    ):
        """
        Apply HC depth update on residual streams.

        Args:
            hyper_hidden: HC residual streams `(..., n, d)`.
            layer_out: Wrapped module output `(..., d)`.
            beta: Per-stream merge coefficients `(..., n)`.
            gate: Optional output gate. `None`/`1` means identity.
        """
        if self.is_trivial:
            raise ValueError("depth_connection is not available when expansion_rate is None")
        if self._is_identity_gate(gate):
            gated_out = layer_out
        else:
            gated_out = gate * layer_out
        return hyper_hidden + gated_out.unsqueeze(-2) * beta.unsqueeze(-1)

    def _apply_prenorm(
        self,
        layer_input: Tensor,
        scale: Tensor | None = None,
        shift: Tensor | None = None,
    ):
        """
        Apply optional prenorm and external affine modulation.

        `scale` and `shift` must be both set or both `None`.
        """
        if self.prenorm is None:
            return layer_input
        else:
            if scale is not None and shift is not None:
                if not self.prenorm_is_unlearnable:
                    raise ValueError(
                        "External `scale`/`shift` requires a parameter-free prenorm, "
                        f"but got `{self.prenorm}` with internal affine/parameters. "
                        "Set prenorm affine off (e.g. `elementwise_affine=False` or "
                        "`affine=False`) or remove external `scale`/`shift`."
                    )
                return self.prenorm(layer_input) * scale + shift

            if scale is None and shift is None:
                return self.prenorm(layer_input)

            raise ValueError(
                "Both `scale` and `shift` must be set together (or both None). "
                f"Got scale={scale is not None}, shift={shift is not None}."
            )

    def _check_prenorm_is_unlearnable(self):
        """
        Return True only if prenorm is parameter-free and has no internal affine.

        This guard prevents double affine when external `scale`/`shift` is provided.
        """
        if self.prenorm is None:
            return True

        prenorm = self.prenorm
        if isinstance(prenorm, Norm):
            prenorm = prenorm.norm_fn

        for module in prenorm.modules():
            elementwise_affine = getattr(module, "elementwise_affine", None)
            if elementwise_affine is True:
                return False

            affine = getattr(module, "affine", None)
            if affine is True:
                return False

        # Reject any learnable/fixed parameters in prenorm to avoid double affine.
        # External scale/shift expects prenorm to be parameter-free.
        return not any(True for _ in prenorm.parameters())

    def _fallback(
        self,
        H: Tensor,
        *args,
        scale: Tensor | None = None,
        shift: Tensor | None = None,
        gate: Tensor | float | int | None = None,
        **kwargs
    ):
        """Residual fallback path used when `expansion_rate is None`."""
        H = self._apply_prenorm(H, scale=scale, shift=shift)

        layer_output = self.module(H, *args, **kwargs)
        if not isinstance(layer_output, tuple):
            if self._is_identity_gate(gate):
                return layer_output + H
            return layer_output * gate + H
        else:
            layer_output, *other_outputs = layer_output
            if self._is_identity_gate(gate):
                return layer_output + H, *other_outputs
            return layer_output * gate + H, *other_outputs

    def forward(
        self,
        H: Tensor,
        *args,
        scale: Tensor | None = None,
        shift: Tensor | None = None,
        gate: Tensor | float | int | None = None,
        **kwargs
    ):
        """
        Forward pass for HC wrapper.

        Args:
            H: Input hidden states. In HC mode, expected shape is `(b*n, ..., c)`.
            *args/**kwargs: Forward arguments passed to wrapped `module`.
            scale: Optional external scale for prenorm output.
            shift: Optional external shift for prenorm output.
            gate: Optional output gate. `None`/`1` means identity.

        Returns:
            Tensor or tuple: same return structure as wrapped module, with HC merged output.
        """
        if self.is_trivial:
            return self._fallback(H, *args, gate=gate, scale=scale, shift=shift, **kwargs)

        H = rearrange(H, "(b n) ... c -> b ... n c", n=self.expansion_rate)

        layer_input, hyper_hidden, beta = self.width_connection(H)
        layer_input = self._apply_prenorm(layer_input, scale=scale, shift=shift)
        layer_output = self.module(layer_input, *args, **kwargs)

        if not isinstance(layer_output, tuple):
            H = self.depth_connection(hyper_hidden, layer_output, beta, gate=gate)
            return rearrange(H, "b ... n c -> (b n) ... c")
        else:
            layer_output, *other_outputs = layer_output
            H = self.depth_connection(hyper_hidden, layer_output, beta, gate=gate)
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

    @staticmethod
    def _is_identity_gate(gate: Tensor | float | int | None) -> bool:
        return gate is None or (isinstance(gate, (int, float)) and gate == 1)
# EOF
