from typing import Tuple, Optional, List, Literal, Dict
from dataclasses import dataclass, asdict

from torch import nn, Tensor
from einops import rearrange
from transformers.cache_utils import Cache

from deepaudio.module.attention import Attention
from deepaudio.module.mixer import Mixer
from deepaudio.module.norm import NormType, Norm
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.module.modulation import AdaNorm
from deepaudio.utils.random import RandomProjection

from .config import AttentionConfig, HyperConnectionConfig
from .utils import FFN


@dataclass
class LayerConfig:
    hidden_size: int
    groups: int
    norm_type: Norm
    attn_config: AttentionConfig
    hc_config: HyperConnectionConfig
    window_size: Tuple[int, int] = (8, 0)
    num_deep_embeddings: Optional[int] = None
    deep_embed_level: int = 1
    use_prompt: bool = False
    modulation_with_attn: bool = False


class Layer(nn.Module):
    def __init__(
        self,
        config: LayerConfig,
        *,
        layer_idx: int = None
    ):
        super().__init__()

        self.config = config
        self.use_prompt = config.use_prompt

        if self.use_prompt:
            self.modulation = AdaNorm(
                hidden_size=config.hidden_size,
                num_param_sets=4,
                use_attention=config.modulation_with_attn,
                return_gate=True
            )
        else:
            self.modulation = lambda hidden_state, prompt: (None, ) * 4

        self.group_attn =  HyperConnection(
                Mixer(
                    num_channels=config.hidden_size,
                    num_tokens=config.groups,
                ),
                prenorm=Norm(
                    config.norm_type,
                    config.hidden_size,
                    elementwise_affine=not self.use_prompt,
                ),
                hidden_size=config.hidden_size,
                **asdict(config.hc_config)
            )

        self.time_attn = HyperConnection(
            Attention(
                hidden_size=config.hidden_size,
                causal=True,
                window_size=config.window_size,
                layer_idx=layer_idx,
                **asdict(config.attn_config),
            ),
            prenorm=Norm(
                config.norm_type,
                config.hidden_size,
                elementwise_affine=not self.use_prompt
            ),
            hidden_size=config.hidden_size,
            **asdict(config.hc_config)
        )

        self.ffn = HyperConnection(
            FFN(config.hidden_size, config.num_deep_embeddings, config.deep_embed_level),
            prenorm=Norm(config.norm_type, config.hidden_size, elementwise_affine=not self.use_prompt),
            hidden_size=config.hidden_size,
            **asdict(config.hc_config)
        )

    def forward(
        self,
        hidden_state: Tensor, # B, T, K, D
        prompt: Tensor = None,
        indices: Tensor = None, # B, T, K
        past_key_values: Cache = None
    ):
        if self.config.use_prompt and prompt is None:
            raise ValueError("prompt should not be None when use_prompt is True.")

        x = HyperConnection.reduce(hidden_state, self.config.hc_config.expansion_rate)
        scale_shift_gates = self.modulation(x, prompt)

        hidden_state = self._attn_on_group(hidden_state, scale_shift_gates[0], scale_shift_gates[1])
        hidden_state = self._attn_on_time(hidden_state, scale_shift_gates[2], past_key_values=past_key_values)
        hidden_state = self._ffn(hidden_state, indices=indices, scale_shift_gate=scale_shift_gates[3])
        return hidden_state

    def _attn_on_group(
        self,
        hidden_state: Tensor,
        scale_shift_gate_0: Dict[Literal["scale", "shift", "gate"], Tensor] | None = None,
        scale_shift_gate_1: Dict[Literal["scale", "shift", "gate"], Tensor] | None = None,
    ) -> Tensor:
        scale_shift_gate_0 = _default(scale_shift_gate_0, {})
        scale_shift_gate_1 = _default(scale_shift_gate_1, {})
        B, T, C = hidden_state.shape

        # Intra
        _rearrange_intra_group = lambda tensor_or_dict: _rearrange(
            tensor_or_dict,
            "b t (g1 g2 c) -> (b t g1) g2 c",
            g1=self.group_splits[0], g2=self.group_splits[1]
        )

        feature_map = _rearrange_intra_group(hidden_state)
        feature_map = self.group_attns["intra"].forward(feature_map, **_rearrange_intra_group(scale_shift_gate_0))
        feature_map = rearrange(
            feature_map,
            "(b t g1) g2 c -> b t (g1 g2 c)",
            b=B, g1=self.group_splits[0],
        )
        # Inter
        _rearrange_inter_group = lambda tensor_or_dict: _rearrange(
            tensor_or_dict,
            "b t (g1 g2 c) -> (b t) g1 (g2 c)",
            g1=self.group_splits[0], g2=self.group_splits[1]
        )

        feature_map = _rearrange_inter_group(feature_map)
        feature_map = self.group_attns["inter"].forward(feature_map, **_rearrange_inter_group(scale_shift_gate_1))
        feature_map = rearrange(
            feature_map,
            "(b t) g1 (g2 c) -> b t (g1 g2 c)",
            b=B, g2=self.group_splits[-1]
        )
        return feature_map

    def _attn_on_time(
        self,
        hidden_state: Tensor,
        scale_shift_gate: Dict[Literal["scale", "shift", "gate"], Tensor] | None = None,
        past_key_values: Cache | None = None
    ) -> Tensor:
        scale_shift_gate = _default(scale_shift_gate, {})
        hidden_state, *_ = self.time_attn.forward(
            hidden_state, past_key_values=past_key_values, **scale_shift_gate
        )
        return hidden_state

    def _ffn(
        self,
        hidden_state: Tensor,
        indices: Tensor | None = None,
        scale_shift_gate: Dict[Literal["scale", "shift", "gate"], Tensor] | None = None
    ):
        scale_shift_gate = _default(scale_shift_gate, {})
        hidden_state = self.ffn.forward(hidden_state, indices=indices, **scale_shift_gate) # B x T x C
        return hidden_state

    @property
    def hyper_connections(self):
        return [
            self.group_attns["intra"],
            self.group_attns["inter"],
            self.time_attn,
            self.ffn
        ]


@dataclass
class Config:
    num_layers: int
    layer_config: LayerConfig
    num_embeddings: int
    share_random_proj: bool = False


class GridTransformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.num_layers = config.num_layers
        self.layer_config = config.layer_config
        self.use_prompt = self.layer_config.use_prompt
        self.use_deep_embed = self.layer_config.num_deep_embeddings is not None
        self.share_random_proj = config.share_random_proj

        self.layers: List[Layer] = nn.ModuleList([
            Layer(self.layer_config, layer_idx=i)
            for i in range(self.num_layers)
        ])

        if self.use_deep_embed:
            if self.share_random_proj:
                self.random_proj = RandomProjection(
                    num_embeddings=config.num_embeddings,
                    groups=self.layer_config.groups,
                    num_buckets=self.layer_config.num_deep_embeddings,
                )
            else:
                self.random_projs = nn.ModuleList([
                    RandomProjection(
                        num_embeddings=config.num_embeddings,
                        groups=self.layer_config.groups,
                        num_buckets=self.layer_config.num_deep_embeddings,
                    )
                    for _ in range(self.num_layers)
                ])

        if self.use_prompt:
            self.prompt_proj = nn.LazyLinear(self.layer_config.hidden_size)

    def forward(
        self,
        feature_map: Tensor,
        prompt: Tensor | None = None,
        grid_indices: Tensor | None = None,
        past_key_values: Cache | None = None
    ):
        feature_map = HyperConnection.expand(feature_map, self.expansion_rate)

        if self.use_prompt:
            prompt = self.prompt_proj(prompt)

        indices = None
        if self.use_deep_embed and self.share_random_proj:
            indices = self.random_proj(grid_indices)

        for i, layer in enumerate(self.layers):
            if self.use_deep_embed and not self.share_random_proj:
                indices = self.random_projs[i](grid_indices)
            feature_map = layer.forward(
                feature_map,
                prompt=prompt,
                indices=indices,
                past_key_values=past_key_values
            )

        feature_map = HyperConnection.reduce(feature_map, self.expansion_rate)
        return feature_map

    @property
    def expansion_rate(self):
        return self.layer_config.hc_config.expansion_rate

    @classmethod
    def config_from_kwargs(
        cls,
        num_layers: int = 8,
        hidden_size: int = 1024,
        group_splits: Tuple[int, int] = (64, 4),
        window_size: Tuple[int, int] = (-1, -1),
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        backend: str = "auto",
        norm_type: NormType = NormType.RMS,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        modulation_with_attn: bool = False,
        num_deep_embeddings: Optional[int] = None,
        num_embeddings: Optional[int] = None,
        share_random_proj: bool = False,
        deep_embed_level: int = 1
    ):
        attn_config = AttentionConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            backend=backend,
        )
        hc_config = HyperConnectionConfig(
            expansion_rate=expansion_rate,
            dynamic=dynamic_hc,
            manifold_constrained=use_mhc
        )

        return Config(
            num_layers=num_layers,
            layer_config=LayerConfig(
                hidden_size=hidden_size,
                group_splits=group_splits,
                norm_type=norm_type,
                window_size=window_size,
                attn_config=attn_config,
                hc_config=hc_config,
                use_prompt=use_prompt,
                modulation_with_attn=modulation_with_attn,
                num_deep_embeddings=num_deep_embeddings,
                deep_embed_level=deep_embed_level
            ),
            num_embeddings=num_embeddings,
            share_random_proj=share_random_proj
        )

    @classmethod
    def from_kwargs(cls, *args, **kwargs):
        return cls(cls.config_from_kwargs(*args, **kwargs))

    @property
    def hyper_connections(self):
        connections = []
        for layer in self.layers:
            connections.extend(layer.hyper_connections)
        return connections


def _rearrange(x: Tensor | Dict[str, Tensor], *args, **kwargs):
    if isinstance(x, Tensor):
        return rearrange(x, *args, **kwargs)
    else:
        assert isinstance(x, dict)
        return { k: rearrange(v, *args, **kwargs) for k, v in x.items() }


def _default(var, value):
    return var if var is not None else value
# EOF
