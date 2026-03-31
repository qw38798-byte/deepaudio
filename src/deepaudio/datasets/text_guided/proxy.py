import random
from typing import Dict, Tuple, Callable

from torch import Tensor

from .protocol import Triplet


class TaskProxy:
    """
    Route one top-level dataset call to one task implementation.
    """

    def __init__(
        self,
        task_impls: Dict[str, Callable[[int], Triplet]],
        *,
        task_sampling: str = "fixed",
        seed: int | None = None,

    ):
        if not task_impls:
            raise ValueError("task_impls is empty")
        self.task_impls = task_impls
        self.task_names = sorted(task_impls.keys())
        self.task_sampling = task_sampling
        self.rng = random.Random(seed)

    def get_by_task(self, task_name: str, idx: int) -> Tuple[Tensor, str, Tensor]:
        if task_name not in self.task_impls:
            all_names = ", ".join(self.task_names)
            raise KeyError(f"unknown task '{task_name}', available: {all_names}")
        return self.task_impls[task_name][idx]

    def __getitem__(self, idx: int):
        task_name = self._select_task(idx)
        sample = self.get_by_task(task_name, idx)
        return sample

    def _select_task(self, idx: int) -> str:
        return self.rng.choice(self.task_names)
# EOF