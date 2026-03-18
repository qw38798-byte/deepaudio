from typing import List
from functools import cached_property

from torch import nn, Tensor
from einops import repeat, reduce
from einops.layers.torch import Rearrange

from deepaudio.module import Norm
from deepaudio.module.attention.protocol import Attention, Cache
from deepaudio.module.embedding import SinusoidalEmbedding

from .config import LayerConfig, EncoderConfig
from .utils import Projection


_REDUCE = "sum"


class EncoderLayer(nn.Module):
    def __init__(self, config: LayerConfig):
        super().__init__()

        self.config = config

        self.norm = Norm(config.norm_type, config.hidden_size)
        self.self_attn = config.create_hc(
            config.create_attention(
                causal=False,
                rope_theta=None,
            )
        )
        assert not self.self_attn.module.use_rope
        conv = nn.Sequential(
            Rearrange("b t c -> b c t"),
            nn.Conv1d(
                config.hidden_size,
                config.hidden_size,
                kernel_size=3,
                padding=1,
            ),
            Rearrange("b c t -> b t c"),
        )
        self.conv = config.create_hc(conv)
        self.modulation = config.create_hc(config.create_modulation())
        self.projector = config.create_hc(config.create_projector())

    def forward(
        self,
        hidden_state: Tensor,
        condition: Tensor,
    ) -> Tensor:
        hidden_state = self.norm(hidden_state)
        hidden_state, *_ = self.self_attn(hidden_state)
        conv_out = self.conv(hidden_state)
        hidden_state = hidden_state + conv_out
        hidden_state = self.modulation(hidden_state, condition)
        hidden_state = self.projector(hidden_state)
        return hidden_state

    @cached_property
    def muon_parameters(self):
        return [p for n, p in self.named_parameters() if self._use_muon(n, p)]

    @cached_property
    def adamw_parameters(self):
        return [p for n, p in self.named_parameters() if not self._use_muon(n, p)]

    def _use_muon(self, name: str, param: Tensor):
        if param.ndim == 2 and "weight" in name:
            if "self_attn.module" in name:
                return True
            elif "projector.module" in name:
                return True
        return False


class Encoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config

        self.in_proj = Projection(config.layer_config.hidden_size)
        self.cond_proj = Projection(config.layer_config.hidden_size)
        self.positional_embedding = SinusoidalEmbedding(config.layer_config.hidden_size, learnable=True)

        self.layers: List[EncoderLayer] = nn.ModuleList([
            EncoderLayer(config.layer_config)
            for _ in range(config.num_layers)
        ])

    def forward(
        self,
        encoder_input: Tensor,
        condition: Tensor,
    ) -> Tensor:
        encoder_input = self.positional_embedding(encoder_input) + encoder_input
        encoder_input = self.in_proj(encoder_input)
        condition = self.cond_proj(condition)

        if self.use_hc:
            encoder_input = repeat(encoder_input, "b t d -> b t k d", k=self.config.layer_config.expansion_rate)

        for layer in self.layers:
            layer: EncoderLayer
            encoder_input = layer.forward(encoder_input, condition)

        if self.use_hc:
            encoder_input = reduce(encoder_input, "b t k d -> b t d", _REDUCE)
        return encoder_input

    @property
    def use_hc(self):
        return self.config.layer_config.expansion_rate is not None

    @cached_property
    def muon_parameters(self):
        return [p for layer in self.layers for p in layer.muon_parameters]

    @cached_property
    def adamw_parameters(self):
        return  [p for layer in self.layers for p in layer.adamw_parameters] \
            + list(self.in_proj.parameters()) + list(self.cond_proj.parameters()) \
            + list(self.positional_embedding.parameters())


class DecoderLayer(nn.Module):
    def __init__(self, config: LayerConfig, layer_idx: int | None = None):
        super().__init__()

        self.config = config

        self.norm = Norm(config.norm_type, config.hidden_size)
        self.self_attn: Attention = config.create_hc(
            config.create_attention(
                causal=True,
                layer_idx=layer_idx,
                # rope_theta=None,
            )
        )
        assert self.self_attn.module.use_rope
        self.cross_attn: Attention = config.create_hc(
            config.create_attention(
                causal=False,
                rope_theta=None,
            )
        )
        self.projector = config.create_hc(config.create_projector())

    def forward(
        self,
        hidden_state: Tensor,
        memory: Tensor,
        *,
        past_key_values: Cache | None = None,
        prefill: bool = False,
        seqlen_offset: int | None = None,
    ) -> Tensor:
        hidden_state = self.norm(hidden_state)
        hidden_state, *_ = self.self_attn.forward(
            hidden_state,
            past_key_values=past_key_values,
            prefill=prefill,
            seqlen_offset=seqlen_offset,
        )
        hidden_state, *_ = self.cross_attn.forward(
            hidden_state, memory, memory,
        )
        hidden_state = self.projector(hidden_state)
        return hidden_state

    @cached_property
    def muon_parameters(self):
        return [p for n, p in self.named_parameters() if self._use_muon(n, p)]

    @cached_property
    def adamw_parameters(self):
        return [p for n, p in self.named_parameters() if not self._use_muon(n, p)]

    def _use_muon(self, name: str, param: Tensor):
        if param.ndim == 2 and "weight" in name:
            if "self_attn.module" in name:
                return True
            elif "cross_attn.module" in name:
                return True
            elif "projector.module" in name:
                return True
        return False


class Decoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config

        self.layers: List[DecoderLayer] = nn.ModuleList([
            DecoderLayer(config.layer_config, layer_idx=i)
            for i in range(config.num_layers)
        ])

    def forward(
        self,
        hidden_state: Tensor,
        memory: Tensor,
        *,
        past_key_values: Cache | None = None,
        prefill: bool = False,
    ) -> Tensor:
        if self.use_hc:
            hidden_state = repeat(hidden_state, "b t d -> b t k d", k=self.config.layer_config.expansion_rate)

        # Keep a fixed decode position for all layers in this step.
        # Using a mutable global seen-tokens counter per layer can cause
        # deeper layers to observe an off-by-one position.
        seqlen_offset = None

        for layer in self.layers:
            if past_key_values is not None:
                seqlen_offset = past_key_values.get_seq_length(0)

            hidden_state = layer.forward(
                hidden_state,
                memory,
                past_key_values=past_key_values,
                prefill=prefill,
                seqlen_offset=seqlen_offset,
            )

        if self.use_hc:
            hidden_state = reduce(hidden_state, "b t k d -> b t d", _REDUCE)
        return hidden_state

    @property
    def use_hc(self):
        return self.config.layer_config.expansion_rate is not None

    @cached_property
    def muon_parameters(self):
        return [p for layer in self.layers for p in layer.muon_parameters]

    @cached_property
    def adamw_parameters(self):
        return [p for layer in self.layers for p in layer.adamw_parameters]
# EOF
