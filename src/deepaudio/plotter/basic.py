import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from typing import Optional

import torch
from torch import Tensor


def plot_bar(
    data: Tensor, # (B,)
    *args, **kwargs
):
    """
    Plot 1-d tensor as sns.barplot
    """
    assert data.ndim == 1

    return sns.barplot(
        data.detach().cpu(),
        *args, **kwargs
    )


def plot_distribution(
    mean: Tensor, var: Tensor = None, std: Tensor = None,
    *args,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    tight_layout: bool = True,
    **kwargs
):
    """
    Plot the mean and error bars of a distribution.

    Parameters
    ----------
    mean : Tensor
        (N,) Mean of the distribution
    var : Tensor, optional
        (N,) Variance of the distribution. If provided, the square root will be taken to calculate the standard deviation.
    std : Tensor, optional
        (N,) Standard deviation of the distribution. If provided, it will be used directly.
    *args
        Positional arguments to matplotlib.pyplot.bar
    **kwargs
        Keyword arguments to matplotlib.pyplot.bar

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes object with the plot.
    """
    if var is not None:
        std = torch.sqrt(var)

    # Set error bars: if standard deviation exists, add it to the plot parameters
    if std is not None:
        kwargs["yerr"] = std.detach().cpu()

    if ax is None:
        ax = plt.gca()

    ax.bar(range(len(mean)), mean.detach().cpu(), *args, **kwargs)

    if title is not None:
        ax.set_title(title)

    # Fix x-axis tick positions: ensure ticks are precisely aligned with the center of each bar
    ax.xaxis.set_major_locator(ticker.FixedLocator(range(mean.size(0))))
    if tight_layout:
        plt.tight_layout()
    return ax


def plot_heatmap(
    data: Tensor, # (N, K)
    **kwargs,
):
    """

    Parameters
    ----------

    logits : Tensor
        (N, K) Logits

    **kwargs
        Keyword arguments to seaborn.heatmap

    """
    return sns.heatmap(
        data.detach().cpu(),
        annot=True,
        fmt='.1f',
        cmap='YlOrRd',
        square=True,
        cbar=False,
        **kwargs,
    )


def plot_hist(data: Tensor, **histplot_kwargs):
    """
    Plot the histogram of data.

    Parameters
    ----------
    data : Tensor
        1D tensor

    **kwargs
        Keyword arguments to seaborn.histplot

    Returns
    -------
    ax : Axes
        Axes object
    """
    data = data.flatten()

    return sns.histplot(
        data=data.cpu(),
        **histplot_kwargs
    )


def plot_heatmap(
    probs: Tensor, # (N, K)
    *,
    annot: bool = True,
    cbar: bool = False,
    **kwargs,
):
    return sns.heatmap(
        probs.cpu(),
        annot=annot,
        fmt='.1f',
        cmap='YlOrRd',
        square=True,
        cbar=cbar,
        **kwargs,
    )
# EOF
