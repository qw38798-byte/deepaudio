import math
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import List, Tuple

import torch
from torch import Tensor, Size
from torchvision.utils import make_grid
from einops import rearrange


def plot_images(
    image_list: List[Tensor],
    nrow: int = None
):
    if nrow is None:
        nrow = math.ceil(math.sqrt(image_list[0].size(0)))

    k = len(image_list)
    _, axes = plt.subplots(1, k)
    axes: list[Axes]
    if k == 1:
        axes = [axes]

    for image, ax in zip(image_list, axes):
        ax.imshow(make_grid(image.detach().cpu(), nrow=nrow).permute(1, 2, 0))

    for ax in axes:
        ax.set_axis_off()


def plot_patchified_sequence(
    sequence: Tensor,
    patch_shape: Size,
    *,
    nrow: int = 8,
    # scale: bool = True,
    ax: Axes | Tuple[Axes, ...] = None,
    **imshow_kwargs
):
    sequence = sequence.detach().cpu()
    patches = rearrange(sequence, "n (c h w) -> n c h w", h=patch_shape[0], w=patch_shape[1])

    num_channels = patches.size(1)
    if num_channels not in [1, 3, 4]:
        patches = patches.mean(dim=1, keepdim=True)

    # patches = 20 * torch.log10(patches / (patches.max() + 1e-8) + 1e-8)

    if patches.min() < 0:
        pad_value = patches.min()
    else:
        pad_value = 0

    if nrow < 0:
        assert nrow == -1
        nrow = patches.size(0)

    image = make_grid(patches, nrow=nrow, pad_value=pad_value)

    if patches.size(1) == 1:
        image = image.mean(dim=0, keepdim=True)

    if ax is None:
        ax = plt.gca()

    if isinstance(ax, Axes):
        ax.imshow(image.permute(1, 2, 0), cmap='viridis', **imshow_kwargs)
        ax.set_axis_off()
        return ax
    else:
        for a in ax:
            a.imshow(image.permute(1, 2, 0), cmap='viridis', **imshow_kwargs)
            a.set_axis_off()
        return ax
# EOF