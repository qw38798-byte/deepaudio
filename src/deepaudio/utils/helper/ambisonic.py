import math
from typing import Literal

import torch
from torch import Tensor


def A_format_to_B_format(
    ambisonic: Tensor,
    format: Literal["ambix", "fuma"] = "ambix",
    norm: Literal["sn3d", "n3d", "fuma"] = "sn3d",
):
    assert ambisonic.ndim == 2 and ambisonic.size(0) == 4

    if norm == "sn3d":
        scale_factor = 1.0 / math.sqrt(3)
    elif norm == "n3d":
        scale_factor = math.sqrt(3)
    elif norm == "fuma":
        scale_factor = 1.0
    else:
        raise ValueError(f"Unsupported normalization: {norm}")

    W = torch.tensor([1, 1, 1, 1], dtype=torch.float32)
    X = torch.tensor([1, 1, -1, -1], dtype=torch.float32) * scale_factor
    Y = torch.tensor([1, -1, -1, 1], dtype=torch.float32) * scale_factor
    Z = torch.tensor([1, -1, 1, -1], dtype=torch.float32) * scale_factor

    if format == "ambix":
        matrix = torch.stack([W, Y, Z, X])
    elif format == "fuma":
        matrix = torch.stack([W, X, Y, Z])
    else:
        raise ValueError(f"Unsupported format: {format}")

    return matrix @ ambisonic / 4


def scale_ambisonic(
    ambisonic: torch.Tensor,
    max_amplitude: float = 0.9,
):
    """
    _summary_

    Args:
        ambisonic (torch.Tensor): B-format/SN3D

        max_amplitude (float, optional): _description_. Defaults to 0.9.

    Returns:
        _type_: _description_
    """
    W = ambisonic[0]
    scale_factor = max_amplitude / W.abs().max()
    ambisonic = ambisonic * scale_factor
    return ambisonic, scale_factor


def scale_binaural(
    binaural: torch.Tensor,
    max_amplitude: float = 0.9,
):
    scale_factor = max_amplitude / binaural.abs().max()
    binaural = binaural * scale_factor
    return binaural, scale_factor
# EOF