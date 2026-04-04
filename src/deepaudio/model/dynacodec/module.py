from dataclasses import dataclass
from typing import Tuple, Literal, Optional

from torch import nn
from deepaudio.module.act import Snake1d
from deepaudio.module.vector_quantizer.finite_scalar import FSQConfig, FiniteScalarQuantizer
from deepaudio.module.dynamic_conv import DynamicConv1d, DynamicConvTranspose1d, ADTRouter1d


@dataclass
class Config:
    in_channels: int = 2
    sample_rate: int = 44100

    # Architecture
    base_channels: int = 64
    hidden_channels: Tuple[int, ...] = (128, 256, 512, 768, 1024, 1024)
    strides: Tuple[int, ...] = (2, 2, 2, 4, 4, 4)
    experts_per_stage: Tuple[int, ...] = (8, 8, 8, 8, 8, 8)

    # Quantization
    num_codebooks: int = 64
    levels_per_codebook: Tuple[int, ...] = (5, 5, 5, 5)

    # Temporal aggregation
    reference_num_frames: int = 2048

    # Router && ADT
    strategy: Literal["std", "var", "range"] = "std"
    betas: Tuple[float, float, float] = (0.9, 0.999, 0.999)
    prior_strength: Optional[int] = None
    minka_iters: int = 0
    temperature: Literal["log1p", "log"] = "log1p"
    disabled: bool = False
    dropout: Optional[float] = None
    groups_per_stage: Tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    weight_norm: bool = False



class Encoder(nn.Sequential):
    def __init__(self, config: Config):
        project_in = nn.Conv1d(
            config.in_channels,
            config.base_channels,
            kernel_size=7,
            padding=3
        )

        stage_channels = (config.base_channels, *config.hidden_channels)

        layers = [project_in]
        pool_size = config.reference_num_frames
        for stage_index, (in_stage_channels, out_stage_channels) in enumerate(zip(stage_channels[:-1], stage_channels[1:])):
            stride = config.strides[stage_index]
            num_experts = config.experts_per_stage[stage_index]
            num_groups = config.groups_per_stage[stage_index]

            router = ADTRouter1d(
                in_stage_channels,
                num_experts=num_experts,
                betas=config.betas,
                num_groups=num_groups,
                weight_norm=config.weight_norm,
                dropout=config.dropout
            )

            layers.append(nn.Sequential(
                Snake1d(in_stage_channels),
                DynamicConv1d(
                    in_stage_channels,
                    out_stage_channels,
                    kernel_size=2*stride if stride != 1 else 3,
                    num_experts=num_experts,
                    stride=stride,
                    segment_size=pool_size,
                    router=router
                )
            ))
            pool_size //= stride

        super().__init__(*layers)


class Decoder(nn.Sequential):
    def __init__(self, config: Config):
        stage_channels = (config.base_channels, *config.hidden_channels)

        layers = []

        pool_size = config.reference_num_frames

        for stage_index, (in_stage_channels, out_stage_channels) in enumerate(zip(stage_channels[:-1], stage_channels[1:])):
            stride = config.strides[stage_index]
            num_experts = config.experts_per_stage[stage_index]
            num_groups = config.groups_per_stage[stage_index]
            pool_size //= stride

            router = ADTRouter1d(
                out_stage_channels,
                num_experts=num_experts,
                betas=config.betas,
                num_groups=num_groups,
                weight_norm=config.weight_norm,
                dropout=config.dropout
            )

            layers.append(nn.Sequential(
                Snake1d(out_stage_channels),
                DynamicConvTranspose1d(
                    in_channels=out_stage_channels,
                    out_channels=in_stage_channels,
                    kernel_size=2*stride if stride != 1 else 3,
                    num_experts=num_experts,
                    stride=stride,
                    segment_size=pool_size,
                    router=router
                )
            ))

        layers = list(reversed(layers))

        layers.append(nn.Sequential(
            Snake1d(config.base_channels),
            nn.Conv1d(
                config.base_channels,
                config.in_channels,
                kernel_size=7,
                padding=3,
                bias=False,
            ),
            nn.Tanh()
        ))

        super().__init__(*layers)


class Quantizer(FiniteScalarQuantizer):
    def __init__(self, config: Config):

        super().__init__(FSQConfig(
            input_dim=config.hidden_channels[-1],
            num_codebooks=config.num_codebooks,
            levels_per_codebook=config.levels_per_codebook
        ))
# EOF
