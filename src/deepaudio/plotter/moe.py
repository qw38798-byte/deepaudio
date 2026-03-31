import math
from typing import Dict, List

from matplotlib import pyplot as plt
from torch import nn

from .basic import plot_distribution
from .monitor.moe import MOEMonitor


def _make_subplot_grid(num_plots: int, ncols: int = 4, base_w: float = 4.0, base_h: float = 3.0):
    ncols = max(1, min(ncols, max(1, num_plots)))
    nrows = math.ceil(num_plots / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(base_w * ncols, base_h * nrows), squeeze=False)
    return fig, list(axes.flat)


class MOEPlotter:
    def __init__(self, monitor: MOEMonitor):
        self.monitor = monitor

    @classmethod
    def from_module(cls, module: nn.Module) -> "MOEPlotter":
        return cls(MOEMonitor.from_module(module))

    def plot_experts(
        self,
        *,
        merge_layers: bool = True,
        max_layers: int | None = None,
    ) -> List[plt.Figure]:
        layer_items = self.monitor.select_layers(["means", "vars"], max_layers=max_layers)
        if not layer_items:
            return []

        if not merge_layers:
            fig_list = []
            for layer, layer_monitor in layer_items:
                fig = plt.figure()
                plot_distribution(layer_monitor["means"], var=layer_monitor["vars"], title=f"expert: {layer}")
                fig_list.append(fig)
            return fig_list

        fig, axes = _make_subplot_grid(len(layer_items), ncols=4, base_w=4.5, base_h=3.2)
        for ax, (layer, layer_monitor) in zip(axes, layer_items):
            plot_distribution(
                layer_monitor["means"],
                var=layer_monitor["vars"],
                title=f"expert: {layer}",
                ax=ax,
            )
        for ax in axes[len(layer_items):]:
            ax.remove()
        fig.tight_layout()
        return [fig]

    def plot_adt(
        self,
        *,
        merge_layers: bool = True,
        max_layers: int | None = None,
    ) -> List[plt.Figure]:
        layer_items = self.monitor.select_layers(["alpha", "temperature"], max_layers=max_layers)
        if not layer_items:
            return []

        if not merge_layers:
            fig_list = []
            for layer, layer_monitor in layer_items:
                fig = plt.figure()
                title = f"alpha: {layer}, temperature: {layer_monitor['temperature']:.2f}"
                if "dropout" in layer_monitor:
                    title += f", dropout: {layer_monitor['dropout']:.2f}"
                plot_distribution(layer_monitor["alpha"], title=title)
                fig_list.append(fig)
            return fig_list

        fig, axes = _make_subplot_grid(len(layer_items), ncols=4, base_w=4.5, base_h=3.2)
        for ax, (layer, layer_monitor) in zip(axes, layer_items):
            title = f"alpha: {layer}, temperature: {layer_monitor['temperature']:.2f}"
            if "dropout" in layer_monitor:
                title += f", dropout: {layer_monitor['dropout']:.2f}"
            plot_distribution(layer_monitor["alpha"], title=title, ax=ax)
        for ax in axes[len(layer_items):]:
            ax.remove()
        fig.tight_layout()
        return [fig]

    def plot_usage(
        self,
        *,
        merge_layers: bool = True,
        max_layers: int | None = None,
    ) -> List[plt.Figure]:
        layer_items = self.monitor.select_layers(["usage"], max_layers=max_layers)
        if not layer_items:
            return []

        if not merge_layers:
            fig_list = []
            for layer, layer_monitor in layer_items:
                fig = plt.figure()
                ax = plot_distribution(layer_monitor["usage"], title=f"usage: {layer}")
                ax.set_ylim(0.0)
                fig_list.append(fig)
            return fig_list

        fig, axes = _make_subplot_grid(len(layer_items), ncols=4, base_w=4.5, base_h=3.2)
        for ax, (layer, layer_monitor) in zip(axes, layer_items):
            plot_distribution(layer_monitor["usage"], title=f"usage: {layer}", ax=ax)
            ax.set_ylim(0.0)
        for ax in axes[len(layer_items):]:
            ax.remove()
        fig.tight_layout()
        return [fig]

    def plot_all(
        self,
        *,
        merge_layers: bool = True,
        max_layers: int | None = None,
    ) -> Dict[str, List[plt.Figure]]:
        return {
            "experts": self.plot_experts(merge_layers=merge_layers, max_layers=max_layers),
            "adt": self.plot_adt(merge_layers=merge_layers, max_layers=max_layers),
            "usage": self.plot_usage(merge_layers=merge_layers, max_layers=max_layers),
        }


def plot_experts(
    module: nn.Module,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    return MOEPlotter.from_module(module).plot_experts(
        merge_layers=merge_layers,
        max_layers=max_layers,
    )


def plot_adt(
    module: nn.Module,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    return MOEPlotter.from_module(module).plot_adt(
        merge_layers=merge_layers,
        max_layers=max_layers,
    )


def plot_usage(
    module: nn.Module,
    *,
    merge_layers: bool = True,
    max_layers: int | None = None,
):
    return MOEPlotter.from_module(module).plot_usage(
        merge_layers=merge_layers,
        max_layers=max_layers,
    )
