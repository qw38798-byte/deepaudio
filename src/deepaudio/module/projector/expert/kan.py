# Modified from: https://raw.githubusercontent.com/Blealtan/efficient-kan/refs/heads/master/src/efficient_kan/kan.py
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from deepaudio.module import Act

from .config import KANConfig


class KAN(nn.Module):
    def __init__(self, config: KANConfig):
        super().__init__()

        self.config = config
        self.grid = nn.Buffer(config.grid)

        self.base_weight = torch.nn.Parameter(Tensor(config.out_features, config.in_features))
        self.spline_weight = torch.nn.Parameter(
            Tensor(config.out_features, config.in_features, config.grid_size + config.spline_order)
        )
        if config.enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                Tensor(config.out_features, config.in_features)
            )

        self.act_fn = Act(config.act_type)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.config.scale_base)
        noise = (torch.rand(
                self.config.grid_size + 1, self.config.in_features, self.config.out_features
            ) - 1 / 2) * self.config.scale_noise / self.config.grid_size

        self.spline_weight.data.copy_(
            (self.config.scale_spline if not self.config.enable_standalone_scale_spline else 1.0)
            * self.curve2coeff(
                self.grid.T[self.config.spline_order : -self.config.spline_order],
                noise,
            )
        )
        if self.config.enable_standalone_scale_spline:
            # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
            torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.config.scale_spline)

    def b_splines(self, x: Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.config.in_features

        grid: Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.config.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )

        assert bases.size() == (
            x.size(0),
            self.config.in_features,
            self.config.grid_size + self.config.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: Tensor, y: Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (Tensor): Input tensor of shape (batch_size, in_features).
            y (Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.config.in_features
        assert y.size() == (x.size(0), self.config.in_features, self.config.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution: Tensor = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.config.out_features,
            self.config.in_features,
            self.config.grid_size + self.config.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.config.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: Tensor):
        assert x.size(-1) == self.config.in_features
        original_shape = x.shape
        x = x.reshape(-1, self.config.in_features)

        base_output = F.linear(self.act_fn(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.config.out_features, -1),
        )
        output = base_output + spline_output

        output = output.reshape(*original_shape[:-1], self.config.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.config.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.config.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.config.grid_size
        grid_uniform = (
            torch.arange(
                self.config.grid_size + 1, dtype=torch.float32, device=x.device
            ).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.config.grid_eps * grid_uniform + (1 - self.config.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.config.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.config.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
            regularize_activation * regularization_loss_activation
            + regularize_entropy * regularization_loss_entropy
        )

    @classmethod
    def from_kwargs(cls, **kwargs):
        config = KANConfig(**kwargs)
        return cls(config)
# EOF