from typing import Optional

import torch
from torch import nn, Tensor

from .router import ADTRouter
from .protocol import Router


class DynamicLinear(nn.Module):
    """
    Dynamic linear layer with a router over multiple expert weight matrices.

    The router produces per-sample attention weights over experts, which are used
    to form a weighted combination of expert weights (and biases) at runtime.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        num_experts: Optional[int] = None,
        router: Optional[Router] = None,
        **adt_kwargs
    ):
        super().__init__()

        assert num_experts is not None or router is not None

        if router is None:
            # num_experts is not None
            router = ADTRouter(
                channels=in_features,
                num_experts=num_experts,
                **adt_kwargs,
            )
        elif num_experts is not None:
            assert router.num_experts == num_experts
        else:
            num_experts = router.num_experts

        self.weight = nn.Parameter(
            torch.empty((num_experts, out_features, in_features))
        )

        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts, out_features))
        else:
            self.bias = None

        self.router = router

        self.reset_parameter()

    def reset_parameter(self):
        for i in range(self.weight.size(0)):
            nn.init.kaiming_normal_(self.weight[i], mode="fan_out")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def manual_forward(self, x: Tensor, attn_weights: Tensor):
        """
        Apply the dynamic linear layer with externally provided routing weights.

        Args:
            x (Tensor): (b ... i)

            attn_weights (Tensor): (b e)

        Returns:
            Tensor: Output tensor of shape (b ... o)
        """
        weight = torch.einsum("be, eoi -> boi", attn_weights, self.weight)
        x = torch.einsum("b ... i, boi -> b ... o", x, weight)

        if self.bias is not None:
            bias = torch.einsum("be, eo -> bo", attn_weights, self.bias)
            bias = bias.view(bias.size(0), *([1] * (x.ndim - 2)), bias.size(1))
            x = x + bias
        return x

    def forward(self, x: Tensor):
        """
        Route inputs through the dynamic linear layer.

        Args:
            x (Tensor): (b ... i)

        Returns:
            Tensor: Output tensor of shape (b ... o)
        """
        attn_weights = self.router(x)
        return self.manual_forward(x, attn_weights)
# EOF
