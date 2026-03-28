# from typing import Optional

# from torch import nn, Tensor

# from deepaudio.model import ModelRegistry, ModelName
# from deepaudio.module import ExpertType, NormType

# from .encoder import Encoder
# from .decoder import Decoder
# from .config import TransformerConfig, EncoderConfig, DecoderConfig, LayerConfig


# @ModelRegistry.register(ModelName.TRANSFORMER)
# class Transformer(nn.Module):
#     def __init__(
#         self,
#         config: TransformerConfig
#     ):
#         super().__init__()

#         self.config = config
#         self.encoder: Encoder = Encoder(config.encoder_config)
#         self.decoder = Decoder(config.decoder_config)

#     def forward(
#         self,
#         q: Tensor,
#         k: Optional[Tensor] = None,
#         v: Optional[Tensor] = None,
#         *,
#         attention_mask: Optional[Tensor] = None,
#         condition: Optional[Tensor] = None,
#         **kwargs
#     ):
#         q, attentions, cache = self.encoder.forward(
#             q,
#             attention_mask=attention_mask,
#             condition=condition,
#             **kwargs
#         )

#         q, attentions, cache = self.decoder.forward(
#             q, k, v,
#             attention_mask=attention_mask,
#             condition=condition,
#             **kwargs
#         )
#         return q, attentions, cache

#     @property
#     def hidden_size(self):
#         return self.config.hidden_size

#     @property
#     def is_causal(self):
#         return self.config.is_causal

#     @property
#     def use_hc(self):
#         return self.config.expansion_rate is not None

#     @classmethod
#     def from_kwargs(
#         cls,
#         encoder_layers: int = 8,
#         decoder_layers: int = 0,
#         hidden_size: Optional[int] = 1024,
#         num_heads: int = 8,
#         num_kv_heads: int = None,
#         encoder_is_causal: Optional[bool] = None,
#         decoder_is_causal: Optional[bool] = None,
#         # Projector
#         expert_type: ExpertType = ExpertType.FFN,
#         num_experts: Optional[int] = None,
#         top_k: int = 2,
#         #
#         norm_type: Optional[NormType] = NormType.RMS,
#         #
#         expansion_rate: Optional[int] = None,
#         dynamic_hc: bool = False,
#         use_mhc: bool = False,
#         #
#         num_conditions: Optional[int] = None,
#         condition_size: Optional[int] = None,
#         # Attention backend
#         attention_backend: Optional[str] = None,
#         attention_allow_fallback: bool = True,
#     ):
#         def create_layer_config(causal):
#             return LayerConfig(
#                 hidden_size=hidden_size,
#                 num_heads=num_heads,
#                 num_kv_heads=num_kv_heads,
#                 causal=causal,
#                 # Projector
#                 expert_type=expert_type,
#                 num_experts=num_experts,
#                 top_k=top_k,
#                 #
#                 norm_type=norm_type,
#                 #
#                 expansion_rate=expansion_rate,
#                 dynamic_hc=dynamic_hc,
#                 use_mhc=use_mhc,
#                 #
#                 num_conditions=num_conditions,
#                 condition_size=condition_size,
#                 attention_backend=attention_backend,
#                 attention_allow_fallback=attention_allow_fallback,
#             )

#         encoder_config = EncoderConfig(
#             num_layers=encoder_layers,
#             layer_config=create_layer_config(encoder_is_causal),
#         )

#         decoder_config = DecoderConfig(
#             num_layers=decoder_layers,
#             layer_config=create_layer_config(decoder_is_causal),
#         )

#         config = TransformerConfig(
#             encoder_config=encoder_config,
#             decoder_config=decoder_config
#         )
#         return cls(config)
# # EOF
