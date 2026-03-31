from typing import Tuple

import torch
from torch import Tensor
from torchvision.utils import make_grid
from einops import rearrange
from matplotlib.axes import Axes
from matplotlib import pyplot as plt


def plot_grid(
    grid: Tensor,
    mask: Tensor = None,
    *,
    ax: Axes | Tuple[Axes, ...] = None,
    mask_color: float | Tuple[float, ...] | Tuple[int, ...] = (100, 150, 245),
    **imshow_kwargs
):
    # grid: (H, W, c, h, w)
    assert grid.ndim == 5

    # mask: (H, W)
    if mask is not None:
        assert mask.ndim == 2 and grid.shape[:2] == mask.shape
        mask = mask.bool()
        M = torch.ones(*grid.shape[:2], 4, *grid.shape[-2:]) # H, W, c, h, w

        if not isinstance(mask_color, tuple):
            mask_color = (mask_color, ) * 3

        if not isinstance(mask_color[0], float):
            mask_color = torch.tensor(mask_color) / 255
        else:
            mask_color = torch.tensor(mask_color)

        M[..., :3, :, :] *= mask_color.view(1, 1, 3, 1, 1)

        M[..., 3, :, :] = (~mask).view(*mask.shape, 1, 1, 1).expand(-1, -1, -1, *grid.shape[-2:]).squeeze(2)
        M = M.detach().cpu()
        M = make_grid(rearrange(M, "h w ... -> (h w) ..."), nrow=grid.shape[1])

    use_gray_map = False

    grid = grid.detach().cpu()
    num_channels = grid.size(2)
    if num_channels not in [1, 3, 4]:
        grid = grid.mean(2, keepdim=True)
        use_gray_map = True

    image = make_grid(rearrange(grid, "h w ... -> (h w) ..."), nrow=grid.shape[1])

    if use_gray_map:
        image = image[:1]

    if ax is None:
        ax = plt.gca()

    def _plot_mask(ax):
        if mask is not None:
            ax.imshow(M.float().permute(1, 2, 0))

    if isinstance(ax, Axes):
        ax.imshow(image.permute(1, 2, 0), **imshow_kwargs)
        _plot_mask(ax)
        ax.set_axis_off()
    else:
        for a in ax:
            a.imshow(image.permute(1, 2, 0), **imshow_kwargs)
            _plot_mask(a)
            a.set_axis_off()
        return ax
# EOF