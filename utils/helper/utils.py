from typing import Dict, List, Mapping

from torch import Tensor


def move_batch(batch: Tensor | Dict | List, device: str = "cpu"):
    if isinstance(batch, Tensor):
        return batch.to(device)
    elif isinstance(batch, Mapping):
        new_batch = {}
        for k, v in batch.items():
            if isinstance(v, Tensor):
                v = v.to(device)
            new_batch[k] = v
        return new_batch
    else:
        new_batch = []
        for b in batch:
            if isinstance(b, Tensor):
                b = b.to(device)
            new_batch.append(b)
        return new_batch