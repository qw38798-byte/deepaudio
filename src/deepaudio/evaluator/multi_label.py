from typing import Dict, Literal

from torchmetrics.classification import (
    MultilabelStatScores,
    MultilabelAccuracy,
    MultilabelPrecision,
    MultilabelRecall,
    MultilabelF1Score,
    MultilabelAveragePrecision,
)
from torch import nn, Tensor


class MultiLabelEvaluator(nn.Module):
    def __init__(
        self,
        num_classes: int,
        threshold: float = 0.5,
    ):
        super().__init__()

        self.threshold = threshold

        self.batch_metrics: Dict[
            Literal["accuracy", "precision", "recall", "macro_f1", "micro_f1"],
            MultilabelStatScores
        ] = nn.ModuleDict({
            "accuracy": MultilabelAccuracy(
                num_labels=num_classes,
                threshold=threshold
            ),
            "precision": MultilabelPrecision(
                num_labels=num_classes,
                threshold=threshold
            ),
            "recall": MultilabelRecall(
                num_labels=num_classes,
                threshold=threshold
            ),
            "macro_f1": MultilabelF1Score(
                num_labels=num_classes,
                threshold=threshold
            ),
            "micro_f1": MultilabelF1Score(
                num_labels=num_classes,
                average="micro",
                threshold=threshold
            ),
        })

        self.epoch_metrics: Dict[Literal["mAP"], MultilabelStatScores] = {
           "mAP": MultilabelAveragePrecision(num_labels=num_classes)
        }

    def forward(self, predict: Tensor, label: Tensor):
        batch_metrics = {
            f"{metric}@{self.threshold}": fn(predict, label)
            for metric, fn in self.batch_metrics.items()
        }
        return batch_metrics

    def update(self, predict: Tensor, label: Tensor):
        for metric, fn in self.epoch_metrics.items():
            fn.update(predict, label)

    def compute(self):
        return {
            metric: fn.compute()
            for metric, fn in self.epoch_metrics.items()
        }
# EOF