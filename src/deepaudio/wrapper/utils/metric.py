from typing import Dict, List
from pathlib import Path

import torch
from torch import Tensor

from deepaudio.utils.io import IOHandler


METRIC = Dict[str, Tensor]


def collate_metric_list(
    metric_list: List[METRIC],
):
    name_list = metric_list[0].keys()
    return {
        name: [metric[name] for metric in metric_list]
        for name in name_list
    }


def save_metrics(
    metrics: Dict[str, List[Tensor]],
    file_path: Path,
    *,
    handler: IOHandler = None,
    row_names: List[str] = None
):
    if handler is None:
        handler = IOHandler()

    name_list = list(metrics.keys())

    tensor = torch.tensor([ metrics[name] for name in name_list]) # (num_metrics, num_samples)

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    handler.save_csv(
        file_path,
        tensor.T,
        column_names=name_list,
        row_names=row_names,
    )
    return metrics
# EOF