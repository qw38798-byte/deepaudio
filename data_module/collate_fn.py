from typing import Optional
from einops import rearrange

import torch
from torch import Tensor, nn
from torch.utils.data._utils.collate import default_collate


class AlignSegmentCollateFn:
    def __init__(
        self,
        sample_rate: Optional[int] = None,
        duration: Optional[float] = None,
        segment_length: Optional[int] = None,
        index: int = 0
    ):
        if segment_length is not None:
            assert sample_rate is None and duration is None
        else:
            segment_length = int(sample_rate * duration)

        self.segment_length = segment_length
        self.index = index

    def __call__(self, sample_list):
        batch = []
        for sample in sample_list:
            if isinstance(sample, Tensor):
                sample = _pad(sample, self.segment_length)
            else:
                sample = (
                    *sample[:self.index],
                    _pad(sample[self.index], self.segment_length),
                    *sample[self.index + 1:],
                )
                # print(sample[self.index].shape)
            batch.append(sample)
        return default_collate(batch)


class FlattenCollateFn:
    def __init__(
        self,
        start_dim: int = 0,
        end_dim: int = 1,
    ):
        self.start_dim = start_dim
        self.end_dim = end_dim

    def __call__(self, sample_list):
        batch = torch.stack(sample_list)
        return batch.flatten(self.start_dim, self.end_dim)


def _pad(x: Tensor, target_length: int):
    n_pad = target_length - x.size(-1)
    if n_pad > 0:
        return nn.functional.pad(x, (0, n_pad))
    elif n_pad < 0:
        return x[:, :target_length]
    return x