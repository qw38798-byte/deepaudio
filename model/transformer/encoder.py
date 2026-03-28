from typing import Any, Tuple, List, Optional
from dataclasses import dataclass, field, asdict

from torch import nn, Tensor

from deepaudio.module import Norm, NormType
from deepaudio.module.attention import Attention, KernelBackend
from deepaudio.module.modulation.norm import AdaNorm
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.module.projector import Projector

from .config import AttentionConfig, HyperConnectionConfig, DeepEmbedConfig


@dataclass
class LayerConfig:
    hidden_size: int
    norm_type: NormType | str = NormType.RMS
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)
    hyper_connection_config: HyperConnectionConfig = field(default_factory=HyperConnectionConfig)
    deed_embed_config: DeepEmbedConfig = field(default_factory=DeepEmbedConfig)
    use_prompt: bool = False
    prompt_with_attention: bool = False


class Layer(nn.Module):
    def __init__(self, config: LayerConfig, *, layer_idx: int = None):
        super().__init__()

        self.config = config

        self.use_prompt = config.use_prompt
        if self.use_prompt:
            self.ada_norm = AdaNorm(
                hidden_size=config.hidden_size,
                num_param_sets=2,
                use_attention=config.prompt_with_attention,
                return_gate=True
            )

        self.attn = HyperConnection(
            Attention(
                hidden_size=config.hidden_size,
                layer_idx=layer_idx,
                **asdict(config.attention_config)
            ),
            prenorm=Norm(config.norm_type, config.hidden_size, elementwise_affine=not self.use_prompt),
            hidden_size=config.hidden_size,
            **asdict(config.hyper_connection_config)
        )

        self.proj = HyperConnection(
            Projector.from_kwargs(
                in_features=config.hidden_size,
                out_features=config.hidden_size,
                **asdict(config.deed_embed_config)
            ),
            prenorm=Norm(config.norm_type, config.hidden_size, elementwise_affine=not self.use_prompt),
            hidden_size=config.hidden_size,
            **asdict(config.hyper_connection_config)
        )

    @property
    def is_causal(self):
        return self.config.attention_config.causal

    @property
    def use_rope(self):
        return self.config.attention_config.rope_theta is not None

    def forward(
        self,
        hidden_state: Tensor,
        indices: Tensor | None = None,
        prompt: Tensor | None = None,
        past_key_values: Any = None,
    ):
        if self.use_prompt:
            x = HyperConnection.reduce(hidden_state, self.config.hyper_connection_config.expansion_rate)
            scale_shift_gates = self.ada_norm.forward(x, prompt)
        else:
            scale_shift_gates = ({}, {})

        hidden_state, *_ = self.attn.forward(
            hidden_state,
            **scale_shift_gates[0],
            past_key_values=past_key_values,
        )

        hidden_state = self.proj.forward(
            hidden_state,
            indices=indices,
            **scale_shift_gates[1],
        )

        return hidden_state


@dataclass
class Config:
    layer_configs: Tuple[LayerConfig, ...]
    def __post_init__(self):
        self.expansion_rate = self.layer_configs[0].hyper_connection_config.expansion_rate


class TransformerEncoder(nn.Module):
    def __init__(self, config: Config):
        self.config = config

        super().__init__()

        self.layers: List[Layer] = nn.ModuleList([
            Layer(layer_config, layer_idx=i)
            for i, layer_config in enumerate(config.layer_configs)
        ])

        self.expansion_rate = config.layer_configs[0].hyper_connection_config.expansion_rate

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor | None = None,
        indices: Tensor | None = None,
        past_key_values: Any = None,
    ):
        hidden_state = HyperConnection.expand(hidden_state, self.expansion_rate)

        for layer in self.layers:
            hidden_state = layer.forward(
                hidden_state,
                prompt=prompt,
                indices=indices,
                past_key_values=past_key_values,
            )

        hidden_state = HyperConnection.reduce(hidden_state, self.expansion_rate)
        return hidden_state

    @classmethod
    def config_from_kwargs(
        cls,
        num_layers: int,
        hidden_size: int,
        norm_type: NormType | str = NormType.RMS,
        causal: bool = False,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        rope_theta: Optional[float] = 10000.,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        prompt_with_attention: bool = False,
        num_embeddings: Optional[int] = None,
        num_groups: Optional[Tuple[int, ...]] = None,
        deep_embed_level: int = 1,
        padding_idx: Optional[int] = None,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        attention_config = AttentionConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            causal=causal,
            rope_theta=rope_theta,
            backend=backend,
        )

        hyper_connection_config = HyperConnectionConfig(
            expansion_rate=expansion_rate,
            dynamic=dynamic_hc,
            manifold_constrained=use_mhc,
        )

        deep_embed_config = DeepEmbedConfig(
            num_embeddings=num_embeddings,
            num_groups=num_groups,
            deep_embed_level=deep_embed_level,
            padding_idx=padding_idx,
        )

        layer_configs = tuple(
            LayerConfig(
                hidden_size=hidden_size,
                norm_type=norm_type,
                attention_config=attention_config,
                hyper_connection_config=hyper_connection_config,
                deed_embed_config=deep_embed_config,
                use_prompt=use_prompt,
                prompt_with_attention=prompt_with_attention,
            )
            for _ in range(num_layers)
        )
        return Config(layer_configs=layer_configs)

    @classmethod
    def from_kwargs(
        cls,
        num_layers: int,
        hidden_size: int,
        norm_type: NormType | str = NormType.RMS,
        causal: bool = False,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        rope_theta: Optional[float] = 10000.,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        prompt_with_attention: bool = False,
        num_embeddings: Optional[int] = None,
        num_groups: Optional[Tuple[int, ...]] = None,
        deep_embed_level: int = 1,
        padding_idx: Optional[int] = None,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        config = cls.config_from_kwargs(
            num_layers=num_layers,
            hidden_size=hidden_size,
            norm_type=norm_type,
            causal=causal,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            use_prompt=use_prompt,
            prompt_with_attention=prompt_with_attention,
            num_embeddings=num_embeddings,
            num_groups=num_groups,
            deep_embed_level=deep_embed_level,
            padding_idx=padding_idx,
            backend=backend,
        )
        return cls(config)
# EOF
