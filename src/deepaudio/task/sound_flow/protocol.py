"""
SoundFlow 协议定义

设计逻辑：
- 虽然架构上借鉴了 Perceiver IO 的"可学习 latents + cross attention"模式，
- 但设计逻辑和目的完全不同：

Perceiver IO:
- 动机：降低高维输入的计算复杂度
- 设计：latents 作为压缩瓶颈，需要 self-attn 充分交互
- 目标：O(N²) → O(N×L + L² + L×M)

本设计:
- 动机：为流匹配设计统一的源分布
- 设计：码本作为音频模式库，文本通过 cross-attn 选择组合
- 目标：一个码本服务所有生成任务，不需要 self-attn

关键差异：
1. 本设计中，码本是源分布的组成单元，不是中间压缩表示
2. 输出不是最终结果，而是流匹配的起点
3. 没有 self-attn：码本模式独立，文本通过 attention 完成选择
"""

from typing import Protocol

from torch import nn, Tensor

from deepaudio.protocol.optim import OptimizerConfig, SchedulerConfig


class Component(Protocol):
    """组件基础协议"""
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig


class GeneratorByText(Component):
    """
    纯文本生成源分布

    注意：
    - 不持有 codec，只处理 codec embedding
    - 输出固定长度的源分布（codebook_len）
    - 源分布是码本的文本条件化版本
    """
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig

    def generate(self, text: str | list[str]) -> Tensor:
        """
        从文本生成源分布

        Args:
            text: 输入文本

        Returns:
            (B, codebook_len, codec_dim) 源分布
        """
        ...


class GeneratorByTextAndRef(Component):
    """
    文本 + 参考音频生成源分布

    注意：
    - 不持有 codec，ref_codec 由外部传入（已编码好）
    - 输出对齐到参考音频长度的源分布
    - 通过 cross attention 从固定长度源分布对齐到参考长度
    """
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig

    def generate(
        self,
        text: str | list[str],
        ref_codec: Tensor  # (B, T_ref, codec_dim) 已编码好的参考音频
    ) -> Tensor:
        """
        从文本和参考音频生成源分布

        Args:
            text: 输入文本
            ref_codec: 参考音频的 codec embedding

        Returns:
            (B, T_ref, codec_dim) 对齐到参考长度的源分布
        """
        ...


class FlowModel(Component):
    """
    流匹配模型

    学习从源分布到目标分布（codec 隐空间）的速度场
    """
    model: nn.Module
    optimizer_config: OptimizerConfig
    scheduler_config: SchedulerConfig

    def forward(self, z_0: Tensor, z_1: Tensor, text: Tensor, mask: Tensor = None) -> Tensor:
        """
        计算流匹配损失

        Args:
            z_0: 源分布 (B, T, D)
            z_1: 目标分布 (B, T, D)
            text: 文本特征
            mask: 可选的 mask (B, T)

        Returns:
            loss tensor
        """
        ...

    def sample(self, z_0: Tensor, text: Tensor, num_steps: int = 100) -> Tensor:
        """
        从源分布采样到目标分布

        Args:
            z_0: 源分布 (B, T, D)
            text: 文本特征
            num_steps: ODE 求解步数

        Returns:
            (B, T, D) 目标分布
        """
        ...