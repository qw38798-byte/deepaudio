import math
from matplotlib import pyplot as plt
from typing import Dict, List, Iterable, Tuple

from torch import nn, Tensor

from .utils import export_property
from ..basic import plot_distribution


def _group_experts_monitor(monitor_dict: Dict[str, Tensor]):
    """Group expert monitoring metrics by layer into dictionaries."""
    groups = {}

    for key, value in monitor_dict.items():
        if "/expert_means" in key:
            layer = key.replace("/expert_means", "")
            if layer not in groups:
                groups[layer] = {}
            groups[layer]["means"] = value

        elif "/expert_vars" in key:
            layer = key.replace("/expert_vars", "")
            if layer not in groups:
                groups[layer] = {}
            groups[layer]["vars"] = value

        elif "/alpha" in key:
            layer = key.replace("/alpha", "")
            if layer not in groups:
                groups[layer] = {}
            groups[layer]["alpha"] = value

        elif "/temperature" in key:
            layer = key.replace("/temperature", "")
            if layer not in groups:
                groups[layer] = {}
            groups[layer]["temperature"] = value

        elif "/expert_usage" in key:
            layer = key.replace("/expert_usage", "")
            if layer not in groups:
                groups[layer] = {}
            groups[layer]["usage"] = value

    return groups


def _resolve_grouped_monitor(module: nn.Module, grouped_monitor: Dict[str, Tensor] = None):
    if grouped_monitor is not None:
        return grouped_monitor
    experts_monitor = export_property(module, property="monitor")
    return _group_experts_monitor(experts_monitor)


def _select_layers(
    grouped_monitor: Dict[str, Tensor],
    required_keys: Iterable[str],
    max_layers: int | None = None,
) -> List[Tuple[str, Dict[str, Tensor]]]:
    required = set(required_keys)
    layer_items = [
        (layer_name, monitor)
        for layer_name, monitor in sorted(grouped_monitor.items(), key=lambda x: x[0])
        if required.issubset(monitor.keys())
    ]
    if max_layers is not None:
        layer_items = layer_items[:max_layers]
    return layer_items


def _make_subplot_grid(num_plots: int, ncols: int = 4, base_w: float = 4.0, base_h: float = 3.0):
    ncols = max(1, min(ncols, max(1, num_plots)))
    nrows = math.ceil(num_plots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(base_w * ncols, base_h * nrows), squeeze=False)
    return fig, list(axes.flat)


def plot_experts(
    module: nn.Module,
    grouped_monitor: Dict[str, Tensor] = None,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    """
    Plot distribution monitoring charts for experts across network layers.

    Args:
        module: Neural network module to monitor

    Returns:
        List[Figure]: List of distribution plots for each layer
    """
    grouped_monitor = _resolve_grouped_monitor(module, grouped_monitor)
    layers = _select_layers(grouped_monitor, required_keys=["means", "vars"], max_layers=max_layers)
    if not layers:
        return []

    if not merge_layers:
        fig_list = []
        for layer, monitor in layers:
            fig = plt.figure()
            plot_distribution(monitor["means"], var=monitor["vars"], title=f"expert: {layer}")
            fig_list.append(fig)
        return fig_list

    fig, axes = _make_subplot_grid(len(layers), ncols=4, base_w=4.5, base_h=3.2)
    for ax, (layer, monitor) in zip(axes, layers):
        plot_distribution(
            monitor["means"],
            var=monitor["vars"],
            title=f"expert: {layer}",
            ax=ax,
        )
    for ax in axes[len(layers):]:
        ax.remove()
    fig.tight_layout()
    return [fig]


def plot_dirichlet_alpha(
    module: nn.Module,
    grouped_monitor: Dict[str, Tensor] = None,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    """
    Plot distribution monitoring charts for experts across network layers.

    Args:
        module: Neural network module to monitor

    Returns:
        List[Figure]: List of distribution plots for each layer
    """
    grouped_monitor = _resolve_grouped_monitor(module, grouped_monitor)
    layers = _select_layers(grouped_monitor, required_keys=["alpha", "temperature"], max_layers=max_layers)
    if not layers:
        return []

    if not merge_layers:
        fig_list = []
        for layer, monitor in layers:
            fig = plt.figure()
            title = f"alpha: {layer}, temperature: {monitor['temperature']:.2f}"
            if "dropout" in monitor.keys():
                title += f", dropout: {monitor['dropout']:.2f}"
            plot_distribution(monitor["alpha"], title=title)
            fig_list.append(fig)
        return fig_list

    fig, axes = _make_subplot_grid(len(layers), ncols=4, base_w=4.5, base_h=3.2)
    for ax, (layer, monitor) in zip(axes, layers):
        title = f"alpha: {layer}, temperature: {monitor['temperature']:.2f}"
        if "dropout" in monitor.keys():
            title += f", dropout: {monitor['dropout']:.2f}"
        plot_distribution(monitor["alpha"], title=title, ax=ax)
    for ax in axes[len(layers):]:
        ax.remove()
    fig.tight_layout()
    return [fig]


def plot_adt(
    module: nn.Module,
    grouped_monitor: Dict[str, Tensor] = None,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    """
    Plot distribution monitoring charts for experts across network layers.

    Args:
        module: Neural network module to monitor

    Returns:
        List[Figure]: List of distribution plots for each layer
    """
    grouped_monitor = _resolve_grouped_monitor(module, grouped_monitor)
    layers = _select_layers(
        grouped_monitor,
        required_keys=["means", "vars", "alpha", "temperature"],
        max_layers=max_layers,
    )
    if not layers:
        return []

    if not merge_layers:
        fig_list = []
        for layer_name, monitor in layers:
            fig, (ax1, ax2) = plt.subplots(2)
            plot_distribution(
                monitor["means"],
                var=monitor["vars"],
                title=f"expert: {layer_name}",
                ax=ax1,
            )
            plot_distribution(
                monitor["alpha"],
                title=f"temperature: {monitor['temperature']:.2f}",
                ax=ax2,
            )
            fig.tight_layout()
            fig_list.append(fig)
        return fig_list

    fig, axes = plt.subplots(
        nrows=len(layers),
        ncols=2,
        figsize=(9.0, max(3.0, 2.8 * len(layers))),
        squeeze=False,
    )
    for row, (layer_name, monitor) in enumerate(layers):
        plot_distribution(
            monitor["means"],
            var=monitor["vars"],
            title=f"expert: {layer_name}",
            ax=axes[row][0],
        )
        plot_distribution(
            monitor["alpha"],
            title=f"temperature: {monitor['temperature']:.2f}",
            ax=axes[row][1],
        )
    fig.tight_layout()
    return [fig]


def plot_usage(
    module: nn.Module,
    grouped_monitor: Dict[str, Tensor] = None,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    """
    Plot distribution monitoring charts for experts across network layers.

    Args:
        module: Neural network module to monitor

    Returns:
        List[Figure]: List of distribution plots for each layer
    """
    grouped_monitor = _resolve_grouped_monitor(module, grouped_monitor)
    layers = _select_layers(grouped_monitor, required_keys=["usage"], max_layers=max_layers)
    if not layers:
        return []

    if not merge_layers:
        fig_list = []
        for layer, monitor in layers:
            fig = plt.figure()
            ax = plot_distribution(monitor["usage"], title=f"usage: {layer}")
            ax.set_ylim(0.0)
            fig_list.append(fig)
        return fig_list

    fig, axes = _make_subplot_grid(len(layers), ncols=4, base_w=4.5, base_h=3.2)
    for ax, (layer, monitor) in zip(axes, layers):
        plot_distribution(monitor["usage"], title=f"usage: {layer}", ax=ax)
        ax.set_ylim(0.0)
    for ax in axes[len(layers):]:
        ax.remove()
    fig.tight_layout()
    return [fig]


def plot_moe_monitors(
    module: nn.Module,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
) -> Dict[str, List[plt.Figure]]:
    experts_monitor = export_property(module, property="monitor")
    grouped_monitor = _group_experts_monitor(experts_monitor)

    return {
        "experts": plot_experts(
            None,
            grouped_monitor,
            merge_layers=merge_layers,
            max_layers=max_layers,
        ),
        "adt": plot_dirichlet_alpha(
            None,
            grouped_monitor,
            merge_layers=merge_layers,
            max_layers=max_layers,
        ),
        "usage": plot_usage(
            None,
            grouped_monitor,
            merge_layers=merge_layers,
            max_layers=max_layers,
        ),
    }
# EOF
