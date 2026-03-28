from dataclasses import dataclass
from typing import Optional, Literal, Dict, Any

from deepaudio.module.norm import NormType
from deepaudio.module.projector import Projector, ExpertType
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.module.attention import Attention
from deepaudio.module.modulation import FiLM, HyperModulation


@dataclass
class LayerConfig:
    hidden_size: int = 1024
    num_heads: int = 32
    num_kv_heads: Optional[int] = None
    # Projector
    expert_type: ExpertType = ExpertType.FFN
    num_experts: Optional[int] = None
    top_k: int = 2
    #
    norm_type: Optional[NormType] = NormType.RMS
    #
    expansion_rate: Optional[int] = None
    dynamic_hc: bool = False
    use_mhc: bool = False
    #
    modulation_type: Literal["hyper", "film"] = "film"
    modulation_kwargs: Optional[Dict[str, Any]] = None
    attention_backend: Optional[str] = None
    attention_allow_fallback: bool = True

    def __post_init__(self):
        if self.modulation_kwargs is None:
            match self.modulation_type:
                case "film":
                    self.modulation_kwargs = {}
                case "hyper":
                    self.modulation_kwargs = { "num_experts": 8}

    @property
    def attn_kwargs(self):
        return dict(
            hidden_size=self.hidden_size,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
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

    def create_hc(self, module):
        return HyperConnection(
            module,
            expansion_rate=self.expansion_rate,
            dynamic=self.dynamic_hc,
            manifold_constrained=self.use_mhc,
            hidden_size=self.hidden_size
        )

    def create_modulation(self,):
        match self.modulation_type:
            case "film":
                return FiLM(
                    hidden_size=self.hidden_size,
                    condition_size=self.hidden_size,
                    **self.modulation_kwargs
                )
            case "hyper":
                return HyperModulation(
                    hidden_size=self.hidden_size,
                    **self.modulation_kwargs
                )


@dataclass
class EncoderConfig:
    num_layers: int
    layer_config: LayerConfig


@dataclass
class DecoderConfig(EncoderConfig): ...

@dataclass
class EditFormerConfig:
    encoder_config: EncoderConfig
    decoder_config: DecoderConfig
# EOF
