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
    dim: int = 64
    hiddens_list: Tuple[int, ...] = (128, 256, 512, 768, 1024, 1024)
    stride_list: Tuple[int, ...] = (2, 2, 2, 4, 4, 4)
    experts_list: Tuple[int, ...] = (8, 8, 8, 8, 8, 8)
    num_codebooks: int = 64
    level_list: Tuple[int, ...] = (5, 5, 5, 5) # corresponding to (-1, -0.5, 0, 0.5, 1)
    # TA
    resolution: int = 2048
    # Router && ADT
    strategy: Literal["std", "var", "range"] = "std"
    betas: Tuple[float, float, float] = (0.9, 0.999, 0.999)
    prior_strength: Optional[int] = None
    minka_iters: int = 0
    temperature: Literal["log1p", "log"] = "log1p"
    disabled: bool = False #! Only for comparison
    dropout: Optional[float] = None
    groups_list: Tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    weight_norm: bool = False


class Encoder(nn.Sequential):
    def __init__(self, config: Config):
        project_in = nn.Conv1d(
            config.in_channels,
            config.dim,
            kernel_size=7,
            padding=3
        )

        dim_list = (config.dim, *config.hiddens_list)

        layers = [project_in]
        resolution = config.resolution
        for i, (dim_in, dim_out) in enumerate(zip(dim_list[:-1], dim_list[1:])):
            stride = config.stride_list[i]
            num_experts = config.experts_list[i]
            num_groups = config.groups_list[i]

            router = ADTRouter1d(
                dim_in,
                num_experts=num_experts,
                betas=config.betas,
                num_groups=num_groups,
                weight_norm=config.weight_norm,
                dropout=config.dropout
            )

            layers.append(nn.Sequential(
                Snake1d(dim_in),
                DynamicConv1d(
                    dim_in,
                    dim_out,
                    kernel_size=2*stride if stride != 1 else 3,
                    num_experts=num_experts,
                    stride=stride,
                    pool_size=resolution,
                    router=router
                )
            ))
            resolution //= stride

        super().__init__(*layers)


class Decoder(nn.Sequential):
    def __init__(self, config: Config):
        dim_list = (config.dim, *config.hiddens_list)

        layers = []

        resolution = config.resolution

        for i, (dim_in, dim_out) in enumerate(zip(dim_list[:-1], dim_list[1:])):
            stride = config.stride_list[i]
            num_experts = config.experts_list[i]
            num_groups = config.groups_list[i]
            resolution //= stride

            router = ADTRouter1d(
                dim_out,
                num_experts=num_experts,
                betas=config.betas,
                num_groups=num_groups,
                weight_norm=config.weight_norm,
                dropout=config.dropout
            )

            layers.append(nn.Sequential(
                Snake1d(dim_out),
                DynamicConvTranspose1d(
                    in_channels=dim_out,
                    out_channels=dim_in,
                    kernel_size=2*stride if stride != 1 else 3,
                    num_experts=num_experts,
                    stride=stride,
                    pool_size=resolution,
                    router=router
                )
            ))

        layers = list(reversed(layers))

        layers.append(nn.Sequential(
            Snake1d(config.dim),
            nn.Conv1d(
                config.dim,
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
            hidden_size=config.hiddens_list[-1],
            num_codebooks=config.num_codebooks,
            level_list=config.level_list
        ))
# EOF