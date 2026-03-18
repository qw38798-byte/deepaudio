import torch


def scale_ambisonic(
    ambisonic: torch.Tensor,
    max_amplitude: float = 0.9,
) -> torch.Tensor:
    W = ambisonic[0]
    scale_factor = max_amplitude / W.abs().max()
    ambisonic = ambisonic * scale_factor
    return ambisonic, scale_factor


def scale_binaural(
    binaural: torch.Tensor,
    max_amplitude: float = 0.9,
) -> torch.Tensor:
    scale_factor = max_amplitude / binaural.abs().max()
    binaural = binaural * scale_factor
    return binaural, scale_factor
# EOF