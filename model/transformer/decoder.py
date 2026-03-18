from typing import Any, List

from torch import nn, Tensor
from einops import repeat, reduce

from deepaudio.module import Norm
from deepaudio.module.modulation.condition import ConditionModulation
from deepaudio.module.protocol import Attention, Projector

from .config import LayerConfig, DecoderConfig
from .utils import Projection


class Layer(nn.Module):
    def __init__(self, config: LayerConfig):
        super().__init__()

        self.config = config

        self.sa_norm = Norm(config.norm_type, config.hidden_size)
        self.self_attn: Attention = config.create_hc(config.create_attention(causal=False))

        if config.is_modulated:
            self.condition_modulations: List[ConditionModulation] = [
                config.create_hc(config.create_modulation())
            for _ in range(2)]

        self.ca_norm = Norm(config.norm_type, config.hidden_size)
        self.ca_k_norm = Norm(config.norm_type, config.hidden_size)
        self.ca_v_norm = Norm(config.norm_type, config.hidden_size)
        self.cross_attn: Attention = config.create_hc(config.create_attention(),)

        self.projector: Projector = config.create_hc(nn.Sequential(
            Norm(config.norm_type, config.hidden_size),
            config.create_projector(),
        ))

    @property
    def is_causal(self):
        return self.config.is_causal

    @property
    def use_rope(self):
        return self.config.use_rope

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attention_mask: Tensor = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        *,
        condition: Tensor = None,
        **kwargs,
    ):
        q = self.sa_norm(q)

        q, attentions, cache = self.self_attn.forward(
            q,
            past_key_values=past_key_values,
            prefill=use_cache,
            output_attentions=output_attentions,
            **kwargs,
        )

        if condition is not None:
            q = self.condition_modulations[0].forward(
                q,
                condition=condition,
            )

        q = self.ca_norm(q)
        k = self.ca_k_norm(k)
        v = self.ca_v_norm(v)

        h, attentions, cache = self.cross_attn.forward(
            q, k, v,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            prefill=use_cache,
            output_attentions=output_attentions
        )

        if condition is not None:
            h = self.condition_modulations[1].forward(
                h,
                condition=condition,
            )

        h = self.projector(h)
        return h, attentions, cache


class Decoder(nn.Module):
    def __init__(self, config: DecoderConfig):
        self.num_layers = config.num_layers
        self.layer_config = config.layer_config
        super().__init__()
        self.k_proj = Projection(self.layer_config.hidden_size)
        self.v_proj = Projection(self.layer_config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(self.layer_config) for _ in range(self.num_layers)])

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        attention_mask: Tensor = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        *,
        condition: Tensor = None,
        **kwargs,
    ):
        if len(self.layers) == 0:
            return q, None, None

        k = self.k_proj(k)
        v= self.v_proj(v)

        if self.use_hc:
            q = repeat(
                q, "... d -> ... k d",
                k=self.layer_config.expansion_rate
            )

        for layer in self:
            layer: DecoderLayer
            q, attentions, cache = layer.forward(
                q,
                k,
                v,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                condition=condition,
                **kwargs
        )

        if self.use_hc:
            q = reduce(q, "... k d -> ... d", reduction="sum")

        return q, attentions, cache

    @property
    def use_hc(self):
        return self.layer_config.expansion_rate is not None

    @property
    def is_causal(self):
        return self.layer_config.is_causal

    @property
    def use_rope(self):
        return self.layer_config.use_rope
# EOF