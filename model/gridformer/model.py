from dataclasses import dataclass
from typing import Tuple, Optional, Literal, Dict

from torch import nn, Tensor
from transformers.cache_utils import Cache

from deepaudio.module.norm import NormType
from deepaudio.module.attention import KernelBackend

from ..protocol import GridFormer as _GridFormer
from ..utils import muon_and_other_parameters
from .frame import FrameTransformer, Config as FrameConfig
from .grid import GridTransformer, Config as GridConfig


@dataclass
class Config:
    num_embeddings: int
    hidden_size: int
    frame_config: FrameConfig
    grid_config: GridConfig


class GridFormer(nn.Module, _GridFormer):
    def __init__(self, config: Config):
        super().__init__()

        self.config: Config = config

        group_splits = config.grid_config.layer_config.group_splits
        self.groups = group_splits[0] * group_splits[1]

        self.frame_transformer = FrameTransformer(config.frame_config)
        self.grid_transformer = GridTransformer(config.grid_config)
        self.group_splits = group_splits

    @property
    def muon_and_other_parameters(self):
        return muon_and_other_parameters(
            self,
            include_names=["frame_transformer", "grid_transformer"],
            exclude_names=["embeddings", "embed"],
        )

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor | None = None,
        grid_indices: Tensor | None = None,
        past_key_values: Dict[Literal["frame", "grid"], Cache] | None = None,
    ):
        if hidden_state is None:
            hidden_state = self._embed(grid_indices) # B x T x (G C)

        if past_key_values is None:
            past_key_values = {
                "frame": None,
                "grid": None,
            }

        hidden_state = self.frame_transformer.forward(
            hidden_state,
            prompt=prompt,
            grid_indices=grid_indices,
            past_key_values=past_key_values["frame"],
        )

        hidden_state = self.grid_transformer.forward(
            hidden_state,
            prompt=prompt,
            grid_indices=grid_indices,
            past_key_values=past_key_values["grid"],
        )

        return hidden_state

    @property
    def hyper_connections(self):
        if self.config.grid_config.layer_config.hc_config.expansion_rate is None:
            return None
        return self.frame_transformer.hyper_connections + self.grid_transformer.hyper_connections

    @classmethod
    def from_kwargs(
        cls,
        num_embeddings: int,
        hidden_size: int = 1024,
        group_splits: Tuple[int, int] = (64, 4),
        chunk_sizes: Tuple[int] = (4,),
        steps: Tuple[int | None] = None,
        grid_layers: int = 8,
        window_size: Tuple[int, int] = (-8, 0),
        aggregation: Literal["first", "mean"] = "mean",
        norm_type: NormType | str = NormType.RMS,
        num_heads: int = 8,
        num_kv_heads: int | None = None,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        modulation_with_attn: bool = False,
        num_deep_embeddings: Optional[int] = None,
        deep_embed_level: int = 1,
        share_random_proj: bool = False,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        groups = group_splits[0] * group_splits[1]

        frame_config = FrameTransformer.config_from_kwargs(
            groups=groups,
            share_random_proj=share_random_proj,
            hidden_size=hidden_size,
            chunk_sizes=chunk_sizes,
            steps=steps,
            aggregation=aggregation,
            norm_type=norm_type,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            use_prompt=use_prompt,
            num_deep_embeddings=num_deep_embeddings,
            num_embeddings=num_embeddings,
            deep_embed_level=deep_embed_level,
            backend=backend,
        )
        grid_config = GridTransformer.config_from_kwargs(
            num_layers=grid_layers,
            hidden_size=hidden_size,
            group_splits=group_splits,
            window_size=window_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            backend=backend,
            norm_type=norm_type,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            use_prompt=use_prompt,
            modulation_with_attn=modulation_with_attn,
            num_deep_embeddings=num_deep_embeddings,
            num_embeddings=num_embeddings,
            deep_embed_level=deep_embed_level,
        )

        return cls(Config(
            num_embeddings=num_embeddings,
            hidden_size=hidden_size,
            frame_config=frame_config,
            grid_config=grid_config,
        ))

    @property
    def hidden_size(self):
        return self.config.hidden_size