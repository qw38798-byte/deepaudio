from typing import cast, Optional
from math import sqrt
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.optim.optimizer import (
    _default_to_fused_or_foreach,
    _use_grad_for_differentiable,
    Optimizer
)

from deepaudio.protocol.optim import OptimizerType

from .abc import OptimizerConfig
from .registry import OptimizerConfigRegistry


def _get_scalar_dtype(is_fused=None):
    if is_fused:
        return torch.float32
    return (
        torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
    )


def _single_tensor_sgld(
    params: list[Tensor],
    grads: list[Tensor],
    momentum_buffer_list: list[Tensor],
    state_steps: list[Tensor],
    *,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    data_size: int,
    diagonal_bias: float,
    maximize: bool,
    warmup: int,
):
    for i, param in enumerate(params):
        step = state_steps[i]
        grad = grads[i]

        if maximize:
            grad = -grad

        step += 1

        if weight_decay != 0:
            grad = grad.add_(param, alpha=weight_decay)

        momentum_buffer = momentum_buffer_list[i]
        momentum_buffer.mul_(momentum).addcmul_(grad, grad, value=1-momentum)

        preconditioner = (momentum_buffer + diagonal_bias).rsqrt_()

        param.data.addcmul_(preconditioner, grad, value=-learning_rate * data_size * 0.5)

        if step > warmup:
            noise = torch.randn_like(param.data)
            param.data.addcmul_(noise, preconditioner.sqrt_(), value=-sqrt(learning_rate))


def _multi_tensor_sgld(
    params: list[Tensor],
    grads: list[Tensor],
    momentum_buffer_list: list[Tensor],
    state_steps: list[Tensor],
    *,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    data_size: int,
    diagonal_bias: float,
    maximize: bool,
    warmup: int,
):
    if len(params) == 0:
        return

    grouped_tensors = Optimizer._group_tensors_by_device_and_dtype(
        [params, grads, momentum_buffer_list, state_steps]
    )

    for (
        (
            grouped_params_,
            grouped_grads_,
            grouped_momentum_buffer_list_,
            grouped_state_steps_,
        )
    ), _ in grouped_tensors.values():
        grouped_params = cast(list[Tensor], grouped_params_)
        grouped_grads = cast(list[Tensor], grouped_grads_)
        grouped_momentum_buffer_list = cast(list[Tensor], grouped_momentum_buffer_list_)
        grouped_state_steps = cast(list[Tensor], grouped_state_steps_)

        torch._foreach_add_(grouped_state_steps, 1)

        if maximize:
            grouped_grads = torch._foreach_neg(grouped_grads)

        if weight_decay != 0:
            torch._foreach_add_(grouped_grads, grouped_params, alpha=weight_decay)

        torch._foreach_mul_(grouped_momentum_buffer_list, momentum)
        torch._foreach_addcmul_(
            grouped_momentum_buffer_list,
            grouped_grads,
            grouped_grads,
            1 - momentum
        )

        #! _foreach_rsqrt_ is available since torch 2.7
        preconditioner = torch._foreach_rsqrt_(
            torch._foreach_add(grouped_momentum_buffer_list, diagonal_bias)
        ) #! Notice don't change momentum_buffer

        torch._foreach_addcmul_(
            grouped_params,
            grouped_grads,
            preconditioner,
            -learning_rate * data_size * 0.5
        )

        if grouped_state_steps[0] > warmup:
            noise_tensors = [torch.randn_like(p) for p in grouped_params]

            sqrt_preconditioner = torch._foreach_sqrt_(preconditioner)

            torch._foreach_addcmul_(
                grouped_params,
                noise_tensors,
                sqrt_preconditioner,
                -sqrt(learning_rate)
            )


class SGLD(torch.optim.Optimizer):
    """ Stochastic Gradient Langevin Dynamics
    """
    def __init__(
        self,
        params,
        *,
        lr: float,
        momentum: float = 0.95,
        data_size: int = 1,
        weight_decay: float = 0,
        maximize: bool = False,
        warmup: int = 25,
        diagonal_bias: float = 1e-8,
    ):
        """ Stoachstic Gradient Langevin Dynamics optimizer

        Paper: https://arxiv.org/pdf/1512.07666

        TODO: Support for `parallel_iterations` as in `tfp.optimizer.StochasticGradientLangevinDynamics`

        Parameters
        ----------
        params : list of Tensor
            Parameters to be optimized.
        lr : float
            Learning rate.
        momentum : float, default 0.95
            Decay rate for the momentum buffer.
        data_size : int, default 1
            Number of samples in the dataset.
        weight_decay : float, default 0
            Weight decay (L2 penalty) term.
        maximize : bool, default False
            If True, the loss will be maximized instead of minimized.
        warmup : int, default 25
            Number of warmup iterations.
        diagonal_bias : float, default 1e-8
            Diagonal bias for the preconditioner.
        """
        defaults = dict(
            lr=lr,
            momentum=momentum,
            data_size=data_size,
            weight_decay=weight_decay,
            maximize=maximize,
            warmup=warmup,
            diagonal_bias=diagonal_bias,
            foreach=None,  # 自动选择
            differentiable=False,
            capturable=False
        )
        super().__init__(params, defaults)

    def __setstate__(self, state):
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("momentum", 0.95)
            group.setdefault("data_size", 1)
            group.setdefault("warmup", 25)
            group.setdefault("diagonal_bias", 1e-8)
            group.setdefault("foreach", None)
            group.setdefault("differentiable", False)
            group.setdefault("capturable", False)

            for p in group["params"]:
                p_state = self.state.get(p, {})
                if len(p_state) != 0 and not torch.is_tensor(p_state["step"]):
                    step_val = float(p_state["step"])
                    p_state["step"] = (
                        torch.tensor(
                            step_val, dtype=_get_scalar_dtype(), device=p.device
                        )
                        if group["capturable"]
                        else torch.tensor(step_val, dtype=_get_scalar_dtype())
                    )

    def _init_group(
        self,
        group: dict,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        momentum_buffer_list: list[Tensor],
        state_steps: list[Tensor],
    ):
        for p in group["params"]:
            if p.grad is None:
                continue

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]

            if len(state) == 0:
                state["step"] = (
                    torch.zeros((), dtype=_get_scalar_dtype(), device=p.device)
                    if group["capturable"]
                    else torch.zeros((), dtype=_get_scalar_dtype())
                )

                state["momentum_buffer"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )

            state_steps.append(state["step"])
            momentum_buffer_list.append(state["momentum_buffer"])

    @_use_grad_for_differentiable
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            momentum_buffer_list: list[Tensor] = []
            state_steps: list[Tensor] = []

            self._init_group(
                group,
                params_with_grad=params,
                grads=grads,
                momentum_buffer_list=momentum_buffer_list,
                state_steps=state_steps
            )

            sgld(
                params=params,
                grads=grads,
                momentum_buffer_list=momentum_buffer_list,
                state_steps=state_steps,
                foreach=group["foreach"],
                learning_rate=group["lr"],
                momentum=group["momentum"],
                weight_decay=group["weight_decay"],
                data_size=group["data_size"],
                diagonal_bias=group["diagonal_bias"],
                maximize=group["maximize"],
                warmup=group["warmup"],
            )

        return loss


def sgld(
    params: list[Tensor],
    grads: list[Tensor],
    momentum_buffer_list: list[Tensor],
    state_steps: list[Tensor],
    foreach: Optional[bool] = None,
    maximize: bool = False,
    *,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
    data_size: int,
    diagonal_bias: float,
    warmup: int,
):
    if foreach is None:
        _, foreach = _default_to_fused_or_foreach(
            params, False, use_fused=False
        )

    if foreach and not torch.jit.is_scripting():
        func = _multi_tensor_sgld
    else:
        func = _single_tensor_sgld

    func(
        params,
        grads,
        momentum_buffer_list,
        state_steps,
        maximize=maximize,
        learning_rate=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
        data_size=data_size,
        diagonal_bias=diagonal_bias,
        warmup=warmup,
    )


@OptimizerConfigRegistry.register(OptimizerType.SGLD)
@dataclass
class SGLDConfig(OptimizerConfig):
    lr: float = 1e-4
    momentum: float = 0.95
    data_size: int = 1
    weight_decay: float = 0
    maximize: bool = False
    warmup: int = 25
    diagonal_bias: float = 1e-8
# EOF