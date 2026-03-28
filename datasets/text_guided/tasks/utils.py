from typing import Dict, List

from torch import Tensor

from ..types import SourceName


def mix_tracks(tracks: List[Tensor]) -> Tensor:
    if not tracks:
        raise ValueError("tracks is empty")
    mix = sum(tracks)
    peak = mix.abs().max()
    if peak > 1:
        mix = mix / peak
    return mix


def mix_waveform_dict(waveform_dict: Dict[SourceName, List[Tensor]]) -> Tensor:
    if not waveform_dict:
        raise ValueError("waveform_dict is empty")
    mix: Tensor = sum(mix_tracks(tracks) for tracks in waveform_dict.values())
    peak = mix.abs().max()
    if peak > 1:
        mix = mix / peak
    return mix
