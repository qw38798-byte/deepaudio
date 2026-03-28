from typing import Optional
from functools import cached_property

from torch import nn, Tensor

from deepaudio.module import ExpertType, NormType

from .config import EditFormerConfig, EncoderConfig, DecoderConfig, LayerConfig

from .module import Encoder, Decoder

from .. import ModelName, ModelRegistry


@ModelRegistry.register(ModelName.EDITFORMER)
class EditFormer(nn.Module):
    def __init__(
        self,
        config: EditFormerConfig,
    ):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.encoder_config)
        self.decoder = Decoder(config.decoder_config)

    def forward(
        self,
        encoder_input: Tensor, # (b t d)
        condition: Tensor, # (b l d)
        decoder_input: Tensor # (b t d)
    ):
        memory = self.encoder.forward(encoder_input, condition)
        return self.decoder.forward(decoder_input, memory)

    @classmethod
    def from_kwargs(
        cls,
        num_encoder_layers: int = 8,
        num_decoder_layers: int = 0,
        hidden_size: int = 1024,
        num_heads: int = 8,
        num_kv_heads: Optional[int] = None,
        # Projector
        expert_type: ExpertType = ExpertType.FFN,
        num_experts: Optional[int] = None,
        top_k: int = 2,
        # Norm
        norm_type: Optional[NormType] = NormType.RMS,
        # Hyper-connection
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        # Modulation
        modulation_type: str = "film",
        modulation_kwargs: Optional[dict] = None,
        # Attention backend
        attention_backend: Optional[str] = None,
        attention_allow_fallback: bool = True,
    ):
        layer_config = LayerConfig(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            expert_type=expert_type,
            num_experts=num_experts,
            top_k=top_k,
            norm_type=norm_type,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            modulation_type=modulation_type,
            modulation_kwargs=modulation_kwargs,
            attention_backend=attention_backend,
            attention_allow_fallback=attention_allow_fallback,
        )

        encoder_config = EncoderConfig(
            num_layers=num_encoder_layers,
            layer_config=layer_config,
        )

        decoder_config = DecoderConfig(
            num_layers=num_decoder_layers,
            layer_config=layer_config,
        )

        config = EditFormerConfig(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
        )
        return cls(config)

    @cached_property
    def muon_parameters(self):
        return self.encoder.muon_parameters + self.decoder.muon_parameters

    @cached_property
    def adamw_parameters(self):
        return self.encoder.adamw_parameters + self.decoder.adamw_parameters
# EOF
