from typing import Optional, Tuple

import torch
from torch import nn, Size, Tensor
from einops import rearrange


class Patchifier2D(nn.Module):
    def __init__(
        self,
        patch_height: int = 16,
        patch_width: int = 16,
        overlap_ratio: Tuple[float, float] = None,
    ):
        super().__init__()
        self.patch_height = patch_height
        self.patch_width = patch_width

        if overlap_ratio is None:
            overlap_ratio = (0., 0.)

        self.stride_height = int(patch_height * (1 - overlap_ratio[0]))
        self.stride_width = int(patch_width * (1 - overlap_ratio[1]))

    def forward(self, spectrogram: Tensor):
        """
        Args:
            spectrogram: [B, C, F, T]
            
        Returns:
            patches: [B, num_patches, patch_dim]
            patch_positions: [B, num_patches, 2]  # (f_idx, t_idx)
        """
        B, C, F, T = spectrogram.shape

        patches = spectrogram.unfold(2, self.patch_height, self.stride_height)
        # [B, C, num_patches_h, T, pH]
        patches = patches.unfold(3, self.patch_width, self.stride_width)
        # [B, C, num_patches_h, num_patches_w, pH, pW]

        B, C, num_patches_h, num_patches_w, pH, pW = patches.shape
        num_patches = num_patches_h * num_patches_w

        patches = patches.permute(0, 2, 3, 1, 4, 5)  # [B, H, W, C, pH, pW]
        patches = patches.reshape(B, num_patches, -1)  # [B, num_patches, C*pH*pW]
        return patches, (num_patches_h, num_patches_w)

    def unpatchify(
        self,
        patches: torch.Tensor,
        grid_shape: Tuple[int, int],
        pad_shape: Optional[Size] = (0, 0)
    ) -> torch.Tensor:
        B, num_patches, patch_dim = patches.shape
        patches = patches.view(B, *grid_shape, -1, self.patch_height, self.patch_width)
        patches = patches.permute(0, 3, 1, 4, 2, 5)  # [B, C, H, pH, W, pW]

        spectrogram = rearrange(patches, "b c h pH w pW -> b c (h pH) (w pW)")
        pad_h, pad_w = pad_shape[-2:]
        H, W = spectrogram.shape[-2:]
        return spectrogram[..., :H-pad_h, :W-pad_w]

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad_h = (self.patch_height - H) % self.stride_height
        pad_w = (self.patch_width - W) % self.stride_width
        return nn.functional.pad(x, (0, pad_w, 0, pad_h)), (pad_h, pad_w)

    @property
    def patch_size(self):
        return self.patch_width * self.patch_height

    @property
    def patch_shape(self):
        return self.patch_height, self.patch_width
# EOF