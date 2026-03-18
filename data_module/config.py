from dataclasses import dataclass
from typing import Optional, Callable


@dataclass
class LoaderConfig:
    batch_size: int = 1
    num_workers: int = 64
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    timeout: float = 0
    shuffle: bool = True
    drop_last: bool = False
    collate_fn: Optional[Callable] = None
# EOF