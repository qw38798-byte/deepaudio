from typing import Any, Dict, List

import torch
from torch import nn, Tensor

from ..utils.balancer import DeviationBalancer, UncertaintyBalancer


def _prefix_dict(prefix: str, dictionary: Dict[Any, Any], separator: str = "/"):
    """
    Add a prefix to all keys in a dictionary.

    This utility is primarily used for namespacing loss dictionaries when multiple
    loss components are combined, making logging and monitoring more organized.

    Args:
        prefix: The string to prepend to each key.
        dictionary: The original dictionary.
        separator: Separator between prefix and original key. Defaults to "/".

    Returns:
        A new dictionary with prefixed keys.

    Example:
        >>> prefix_dict("mse", {"loss": 0.5, "aux": 0.1})
        {'mse/loss': 0.5, 'mse/aux': 0.1}
    """
    if not prefix.endswith(separator):
        prefix += separator
    return {prefix + key: value for key, value in dictionary.items()}


class MultipleLoss(nn.Module):
    """
    A flexible container for combining and balancing multiple loss functions.

    This module manages a list of loss functions, applies configurable weighting,
    and optionally employs balancing strategies to stabilize multi-task learning.

    **Key Features:**
    - **Weighted Sum**: Combines losses with static or learnable weights.
    - **Deviation Balancing**: Penalizes deviations between loss components to
      encourage balanced learning across tasks (via `DeviationBalancer`).
    - **Uncertainty Balancing**: Automatically learns task-dependent uncertainty
      to weight losses (via `UncertaintyBalancer`).
    - **Hierarchical Monitoring**: Provides detailed metrics for each loss component
      and balancing module through the `monitor` and `all_monitors` properties.

    The total loss is computed as:
        `total = Σ (weight_i * loss_i) + α * deviation_loss + β * uncertainty_loss`
    where `α` and `β` are enabled by `use_deviation` and `use_uncertainty` respectively.

    Example:
        >>> # Basic usage with two losses
        >>> mse = nn.MSELoss()
        >>> l1 = nn.L1Loss()
        >>> loss_fn = MultipleLoss([mse, l1], loss_weights=[1.0, 0.5])
        >>> total_loss, loss_dict = loss_fn(prediction, target)
        >>> 
        >>> # Advanced usage with balancing
        >>> balanced_loss = MultipleLoss(
        ...     [mse, l1],
        ...     use_uncertainty=True,
        ...     loss_names=["mse", "l1"]
        ... )
    """
    def __init__(
        self,
        loss_modules: List[nn.Module],
        loss_weights: List[float] = None,
        use_deviation: bool = False,
        use_uncertainty: bool = False,
        normalized: bool = True,
        *,
        loss_names: List[str] = None
    ):
        """
        Initialize the MultipleLoss container.

        Args:
            loss_modules: List of loss modules. Each should be callable as
                `loss(input, target)` and return either a scalar Tensor or
                a tuple `(scalar, dict)` where the dict contains sub-component losses.
            loss_weights: Initial static weights for each loss. If `None` (default),
                all weights are set to 1.0. Weights are normalized to sum to 1 if
                `normalize=True`.
            use_deviation: If `True`, enables the `DeviationBalancer` which adds a
                penalty term to encourage balanced magnitudes across losses.
                Defaults to `False`.
            use_uncertainty: If `True`, enables the `UncertaintyBalancer` which
                learns to weight losses based on task-dependent uncertainty.
                Defaults to `False`.
            normalize: If `True` (default), normalizes `loss_weights` to sum to 1.
                Applies to both static weights and uncertainty-based weights.
            loss_names: Descriptive names for each loss module, used for logging
                and monitoring. If `None`, names are generated as `"loss_0"`,
                `"loss_1"`, etc. Must match the length of `loss_modules`.

        Raises:
            AssertionError: If the lengths of `loss_modules`, `loss_weights`, and
                `loss_names` (if provided) do not match.

        Note:
            When both `use_deviation` and `use_uncertainty` are enabled, the final
            loss is normalized by `1 / (1 + 1 + 1) = 1/3` if `normalize=True`.
        """
        super().__init__()

        if loss_weights is None:
            loss_weights = [1.] * len(loss_modules)

        if loss_names is None:
            loss_names = [f"loss_{i}" for i in range(len(loss_modules))]

        self.loss_modules = nn.ModuleList(loss_modules)
        self.loss_weights = [float(weight) for weight in loss_weights]
        self.use_deviation = use_deviation
        self.use_uncertainty = use_uncertainty
        self.normalized = normalized

        self.loss_names = [str(name) for name in loss_names]

        assert len(loss_modules) == len(loss_weights)

        normalized_loss_weights = torch.tensor(loss_weights)
        if self.normalized:
            normalized_loss_weights = normalized_loss_weights / normalized_loss_weights.sum()
        self.normalized_loss_weights = nn.Buffer(normalized_loss_weights)

        if self.use_deviation:
            self.deviation_balancer = DeviationBalancer(self.loss_names)

        if self.use_uncertainty:
            self.uncertainty_balancer = UncertaintyBalancer(self.loss_names, normalized=normalized)

    def forward(self, input: Tensor, target: Tensor):
        """
        Compute the combined loss and a detailed loss dictionary.

        Args:
            input: Model predictions or features.
            target: Ground truth targets.

        Returns:
            A tuple containing:
            - **total_loss** (`Tensor`): The scalar combined loss value.
            - **loss_dict** (`Dict[str, Tensor]`): A dictionary with:
                * Keys like `"mse"`, `"l1"` for each component's main loss.
                * Prefixed keys like `"mse/sub_loss1"` if a component returns a dict.
                * Potentially keys from balancers (e.g., `"uncertainty/weight_mse"`).

        Note:
            Each loss module in `loss_modules` can return either:
            1. A single scalar `Tensor` (e.g., `nn.MSELoss()`).
            2. A tuple `(scalar, dict)` where `dict` contains break-downs
               (e.g., a custom loss returning `total_loss, {"term_a": loss_a}`).
        """
        component_losses = []
        loss_dict = {}

        for name, module in zip(self.loss_names, self.loss_modules):
            loss_output = module(input, target)
            if isinstance(loss_output, tuple):
                component_loss, component_loss_dict = loss_output
                component_losses.append(component_loss)
                loss_dict[name] = component_loss
                loss_dict |= _prefix_dict(name, component_loss_dict)
            else:
                component_losses.append(loss_output)
                loss_dict[name] = loss_output

        raw_loss = torch.stack(component_losses)
        total_loss = (raw_loss * self.normalized_loss_weights).sum()

        if self.use_deviation:
            total_loss += self.deviation_balancer.forward(raw_loss)

        if self.use_uncertainty:
            total_loss += self.uncertainty_balancer.forward(raw_loss)

        if self.normalized:
            total_loss = total_loss / (1 + self.use_deviation + self.use_uncertainty)
        return total_loss, loss_dict

    @property
    def monitor(self):
        """
        Core monitoring metrics for the combiner and its balancers.

        Returns a dictionary with current states useful for logging, including:
        - Static weight for each loss (e.g., `"mse/weight": 0.5`).
        - Learned uncertainty weights if `use_uncertainty=True`.
        - Deviation metrics if `use_deviation=True`.

        This property is typically called by trainers or loggers at each step.

        Returns:
            Dictionary of metric names and their current values.
        """
        monitor = {}

        monitor = {
            f"{loss_name}/weight": self.normalized_loss_weights[i]
            for i, loss_name in enumerate(self.loss_names)
        }

        if self.use_uncertainty:
            monitor |= self.uncertainty_balancer.monitor

        if self.use_deviation:
            monitor |= self.deviation_balancer.monitor
        return monitor

    @property
    def all_monitors(self):
        """
        Recursively collect all monitoring metrics from this combiner and its children.

        This includes metrics from `self.monitor` plus any metrics from loss modules
        that have their own `all_monitors` property. All keys are properly namespaced
        using `prefix_dict`.

        This is useful for obtaining a complete view of the loss hierarchy in
        complex multi-task setups.

        Returns:
            A flat dictionary with all available metrics, prefixed by their origin.

        Example:
            If a child loss module returns `{"internal": 0.2}` from its `all_monitors`,
            it will appear as `"mse/internal": 0.2` in the final dictionary.
        """

        monitor = self.monitor
        for name, module in zip(self.loss_names, self.loss_modules):
            if hasattr(module, "all_monitors"):
                monitor |= _prefix_dict(name, module.all_monitors)
        return monitor
# EOF
