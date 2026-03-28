from dataclasses import dataclass
from typing import Optional, Tuple

from deepaudio.module import NormType
from deepaudio.module.attention import Attention
from deepaudio.module.projector import Projector, ExpertType
from deepaudio.module.modulation import FiLM
from deepaudio.module.hyper_connection import HyperConnection


@dataclass
class HyperConnectionConfig:
    expansion_rate: Optional[int] = None
    dynamic: bool = False
    manifold_constrained: bool = False


@dataclass
class AttentionConfig:
    num_heads: int = 8
    num_kv_heads: Optional[int] = None
    backend: str = "auto"
    causal: Optional[bool] = None
    rope_theta: Optional[float] = None


@dataclass
class DeepEmbedConfig:
    num_embeddings: Optional[int] = None
    num_groups: Tuple[int, ...] = None
    deep_embed_level: int = 0
    padding_idx: Optional[int] = None


@dataclass
class LayerConfig:
    hidden_size: int = 1024
    num_heads: int = 8
    num_kv_heads: Optional[int] = None
    rope_theta: Optional[float] = 10000.
    causal: Optional[bool] = None
    # Projector
    expert_type: ExpertType = ExpertType.FFN
    num_experts: Optional[int] = None
    top_k: int = 2
    #
    norm_type: Optional[NormType] = NormType.LAYER
    #
    expansion_rate: Optional[int] = None
    dynamic_hc: bool = False
    use_mhc: bool = False
    #
    num_conditions: Optional[int] = None
    condition_size: Optional[int] = None
    attention_backend: Optional[str] = None
    attention_allow_fallback: bool = True

    @property
    def is_causal(self):
        return self.causal

    @property
    def use_rope(self):
        return self.rope_theta is not None

    @property
    def is_modulated(self):
        return self.num_conditions is not None and self.condition_size is not None

    @property
    def attn_kwargs(self):
        return dict(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            rope_theta=self.rope_theta,
            causal=self.is_causal,
            backend=self.attention_backend,
            allow_kernel_fallback=self.attention_allow_fallback,
        )

    def create_attention(self, **kwargs):
        kwargs = self.attn_kwargs | kwargs
        return Attention(**kwargs)

    def create_projector(self):
        return Projector.from_kwargs(
            in_features=self.hidden_size,
            out_features=self.hidden_size,
            expert_type=self.expert_type,
            num_experts=self.num_experts,
            top_k=self.top_k
        )

    def create_modulation(self):
        return FiLM(
            hidden_size=self.hidden_size,
            condition_size=self.condition_size,
        )

    def create_hc(self, module):
        return HyperConnection(
            module,
            expansion_rate=self.expansion_rate,
            dynamic=self.dynamic_hc,
            manifold_constrained=self.use_mhc,
            hidden_size=self.hidden_size
        )


@dataclass
class EncoderConfig:
    num_layers: int
    layer_config: LayerConfig

    @property
    def is_causal(self):
        return self.layer_config.is_causal


@dataclass
class DecoderConfig(EncoderConfig): ...


@dataclass
class TransformerConfig:
    encoder_config: EncoderConfig
    decoder_config: DecoderConfig
    @property
    def is_causal(self) -> bool:
        encoder_is_causal = self.encoder_config.num_layers == 0 or self.encoder_config.is_causal
        decoder_is_causal = self.decoder_config.num_layers == 0 or self.decoder_config.is_causal
        return encoder_is_causal and decoder_is_causal

    @property
    def hidden_size(self):
        return self.encoder_config.layer_config.hidden_size

    @property
    def expansion_rate(self):
        return self.encoder_config.layer_config.expansion_rate
# EOF
