import torch
import numpy as np
import random
import math

from torch import Tensor
from torch.utils.data import Sampler, Dataset, DataLoader
from torchvision.datasets import MNIST as _MNIST
from typing import Dict, List, Tuple, Callable
from dataclasses import dataclass


class MNIST(_MNIST):
    def __getitem__(self, indices: int | Tuple[int]):
        if isinstance(indices, int):
            return super().__getitem__(indices)
        else:
            return list(zip(*[_MNIST.__getitem__(self, index) for index in indices]))


@dataclass(eq=False)
class BatchSampler:
    mnist: MNIST
    homogeneous: bool
    num_classes: int
    batch_size: int
    allowed_labels: Tuple[int] = range(10)
    excluded_labels: Tuple[int] = ()
    def __post_init__(self):
        self.allowed_labels = [y for y in self.allowed_labels if y not in self.excluded_labels]
        self.labels = self.mnist.targets.numpy()

        self.label_to_indices: Dict[int, List] = {}
        for idx, label in enumerate(self.labels):
            if label not in self.label_to_indices:
                self.label_to_indices[label] = []
            self.label_to_indices[label].append(idx)

        self.total_indices = list(range(len(self.labels)))

    def __iter__(self):
        for _ in range(len(self)):
            if self.homogeneous:
                random.shuffle(self.allowed_labels)
                labels = self.allowed_labels[:self.num_classes]

                indices = [
                    random.sample(self.label_to_indices[label], k=self.batch_size)
                for label in labels]
                # (X_1, X_2, ..., X_n)
            else:
                indices = [random.sample(self.total_indices, k=self.batch_size)
                for _ in range(self.num_classes)]
            indices = zip(*indices)
            yield indices

    def __len__(self):
        return len(self.mnist) // (self.num_classes * self.batch_size)
# EOF