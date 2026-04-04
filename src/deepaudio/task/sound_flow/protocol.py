from typing import Protocol

from torch import nn, Tensor

from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig


class Component(Protocol):
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig


class GeneratorByText(Component):
    """纯文本生成源分布"""
    def generate(self, text: str | list[str]) -> Tensor:
        ...


class GeneratorByTextAndRef(Component):
    """文本 + 参考音频生成源分布"""
    def generate(
        self,
        text: str | list[str],
        ref_audio: Tensor  # (B, T)
    ) -> Tensor:
          ...


class FlowModel(Component):
    ...