from dataclasses import dataclass, asdict, field, replace
from typing import List, Optional, Tuple, Literal

import torch
from torch import nn, Tensor
from einops import rearrange, repeat
from transformers.cache_utils import Cache

from deepaudio.module.norm import NormType, Norm
from deepaudio.module.mixer import Mixer
from deepaudio.module.attention import Attention, KernelBackend
from deepaudio.module.projector import Projector
from deepaudio.module.hyper_connection import HyperConnection
from deepaudio.utils.overlap import Overlap1d

from .config import HyperConnectionConfig, AttentionConfig, DeepEmbedConfig


@dataclass
class LayerConfig:
    hidden_size: int
    chunk_size: int = 4
    step: Optional[int] = None
    aggregation: Literal["first", "mean"] = "mean"
    norm_type: NormType | str = NormType.RMS
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)
    hyper_connection_config: HyperConnectionConfig = field(default_factory=HyperConnectionConfig)
    deed_embed_config: DeepEmbedConfig = field(default_factory=DeepEmbedConfig)
    use_prompt: bool = False

    def __post_init__(self):
        if self.step is None:
            self.step = self.chunk_size

        if self.chunk_size <= 0:
            raise ValueError(f"`chunk_size` must be positive, got {self.chunk_size}.")
        if self.step <= 0:
            raise ValueError(f"`step` must be positive, got {self.step}.")
        if self.aggregation not in {"first", "mean"}:
            raise ValueError(f"Unsupported aggregation={self.aggregation}")
        if self.attention_config.causal and self.step != self.chunk_size:
            raise ValueError(f"Step must be equal to chunk_size when using causal attention.")


class Layer(nn.Module):
    def __init__(self, config: LayerConfig, *, layer_idx: int = None):
        super().__init__()

        self.config = config
        self.hidden_size = config.hidden_size
        self.chunk_size = config.chunk_size
        self.step = config.step
        self.aggregation = config.aggregation
        self.use_prompt = config.use_prompt

        if self.step != self.chunk_size:
            self.helper = Overlap1d(self.chunk_size, self.step, dimension=1)
        else:
            self.helper = None

        self.mixer = HyperConnection(
            Mixer(
                num_channels=self.hidden_size,
                num_tokens=self.chunk_size,
            ),
            prenorm=Norm(config.norm_type, self.hidden_size),
            hidden_size=self.hidden_size,
            **asdict(config.hyper_connection_config)
        )

        self.attn = HyperConnection(
            Attention(
                hidden_size=self.hidden_size,
                layer_idx=layer_idx,
                **asdict(config.attention_config)
            ),
            prenorm=Norm(config.norm_type, self.hidden_size),
            hidden_size=self.hidden_size,
            **asdict(config.hyper_connection_config)
        )

        if self.use_prompt:
            self.prompt_proj = Projector.from_kwargs(
                in_features=self.hidden_size,
                out_features=self.hidden_size
            )

            self.cross_attn = HyperConnection(
                Attention(
                    hidden_size=self.hidden_size,
                    **asdict(replace(config.attention_config, causal=False, rope_theta=None)),
                ),
                prenorm=Norm(config.norm_type, self.hidden_size),
                hidden_size=self.hidden_size,
                **asdict(config.hyper_connection_config)
            )

        self.proj = HyperConnection(
            Projector.from_kwargs(
                in_features=self.hidden_size,
                out_features=self.hidden_size,
                **asdict(config.deed_embed_config)
            ),
            prenorm=Norm(config.norm_type, self.hidden_size),
            hidden_size=self.hidden_size,
            **asdict(config.hyper_connection_config)
        )

    def _unfold(self, x: Tensor):
        if self.helper is None:
            return rearrange(x, "b (t1 t2) c -> b t1 c t2", t2=self.chunk_size)
        else:
            return self.helper.unfold(x)

    def _fold(self, x: Tensor):
        if self.helper is None:
            return rearrange(x, "b t1 c t2 -> b (t1 t2) c")
        else:
            return self.helper.fold(x)

    def forward(
        self,
        hidden_state: Tensor, # b, t, d
        prompt: Tensor | None,
        indices: Tensor | None = None, # b, t, [g]
        past_key_values: Cache | None = None,
    ):
        if past_key_values is not None and not self.is_causal:
            raise ValueError("Is not causal.")

        input_t = hidden_state.size(1)
        pad_t = _required_right_pad(input_t, self.chunk_size, self.step)
        if pad_t > 0:
            pad = hidden_state.new_zeros(*hidden_state.shape[:1], pad_t, *hidden_state.shape[2:])
            hidden_state = torch.cat([hidden_state, pad], dim=1)

        x_unf = self._unfold(hidden_state) # b x n_chunks x d x chunk_size
        x_unf = x_unf.movedim(-1, -2) # b x n_chunks x chunk_size x d
        x_unf: Tensor = self.mixer(x_unf) # b x n_chunks x chunk_size x d

        if self.aggregation == "first":
            # causal chunk aggregation: each chunk state only depends on its first token
            pitch = x_unf[:, :, 0] # b x n_chunks x d
        else:
            # non-causal chunk aggregation (legacy behavior)
            pitch = x_unf.mean(dim=-2) # b x n_chunks x d
        pitch, *_ = self.attn.forward(pitch, past_key_values=past_key_values) # b x n_chunks x d

        if prompt is not None:
            prompt = self.prompt_proj(prompt)
            # prompt = HyperConnection.expand(prompt, self.config.hc_config.expansion_rate)
            pitch, *_ = self.cross_attn.forward(pitch, prompt, prompt)

        x_unf = repeat(pitch.unsqueeze(dim=-2), "b n 1 c -> b n t c", t=self.chunk_size)
        x_unf = x_unf.movedim(-2, -1) # b x n_chunks x d x chunk_size
        x = self._fold(x_unf) # b, t, d

        if pad_t > 0:
            x = x[:, :input_t]
            hidden_state = hidden_state[:, :input_t]

        # print(x.shape, indices.shape)
        x = self.proj.forward(x, indices=indices)
        return hidden_state + x

    @property
    def is_causal(self):
        return self.step == self.chunk_size

    @property
    def hyper_connections(self):
        if self.use_prompt:
            return [self.mixer, self.attn, self.cross_attn, self.proj]
        else:
            return [self.mixer, self.attn, self.proj]


@dataclass
class Config:
    layer_configs: List[LayerConfig]

    def __post_init__(self):
        layer_is_causal = [layer_config.attention_config.causal for layer_config in self.layer_configs]
        all_true = all(layer_is_causal)
        all_false = not any(layer_is_causal)
        if not (all_true or all_false):
            raise ValueError(
                f"Expected either all causal or all not causal, got {layer_is_causal}"
            )
        self.is_causal = self._is_causal()

    @property
    def num_layers(self):
        return len(self.layer_configs)

    def _is_causal(self):
        layer_is_causal = [layer_config.attention_config.causal for layer_config in self.layer_configs]
        all_true = all(layer_is_causal)
        if not all_true:
            return False

        chunk_size = [config.chunk_size for config in self.layer_configs]
        step = [config.step for config in self.layer_configs]
        all_causal = all([chunk == step for chunk, step in zip(chunk_size, step)])
        if not all_causal:
            return False
        # Hierarchical chunking requires boundary alignment across layers.
        # Enforce a divisible chain, e.g. 8 -> 4 -> 2 is valid, 8 -> 6 -> 2 is invalid.
        for i in range(1, len(chunk_size)):
            prev_c = chunk_size[i - 1]
            cur_c = chunk_size[i]
            if prev_c % cur_c != 0 and cur_c % prev_c != 0:
                return False
        return True


class FrameLevelTransformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()

        self.config = config
        self.is_causal = config.is_causal
        layer_config = config.layer_configs[0]
        self.expansion_rate = layer_config.hyper_connection_config.expansion_rate
        self.hidden_size = layer_config.hidden_size
        self.use_prompt = layer_config.use_prompt

        layers = []
        for i, layer_config in enumerate(config.layer_configs):
            layers.append(Layer(layer_config, layer_idx=i))

        self.layers: List[Layer] = nn.ModuleList(layers)

        if self.use_prompt:
            self.prompt_proj = nn.LazyLinear(self.hidden_size)

    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor | None = None,
        indices: Tensor | None = None,
        past_key_values: Cache | None = None
    ):
        if past_key_values is not None and not self.is_causal:
            raise ValueError("Current configuration is not causal.")

        hidden_state = HyperConnection.expand(hidden_state, self.expansion_rate)

        if prompt is not None:
            prompt = self.prompt_proj(prompt)

        for layer in self.layers:
            hidden_state = layer.forward(
                hidden_state,
                indices=indices,
                prompt=prompt,
                past_key_values=past_key_values
            )

        hidden_state = HyperConnection.reduce(hidden_state, self.expansion_rate)
        return hidden_state

    @classmethod
    def from_kwargs(
        cls,
        hidden_size: int,
        chunk_sizes: Tuple[int] = (4,),
        steps: Tuple[int | None] = None,
        aggregation: Literal["first", "mean"] = "mean",
        norm_type: NormType | str = NormType.RMS,
        causal: bool = False,
        num_heads: int = 8,
        num_kv_heads: int | None = None,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        num_embeddings: int = None,
        num_groups: int = None,
        padding_idx: int = None,
        deep_embed_level: int = 1,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        if steps is None:
            steps = (None, ) * len(chunk_sizes)

        attention_config = AttentionConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            causal=causal,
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

        layer_configs = []
        for chunk_size, step in zip(chunk_sizes, steps):
            layer_configs.append(LayerConfig(
                hidden_size=hidden_size,
                chunk_size=chunk_size,
                step=step,
                aggregation=aggregation,
                norm_type=norm_type,
                attention_config=attention_config,
                hyper_connection_config=hyper_connection_config,
                deed_embed_config=deep_embed_config,
                use_prompt=use_prompt,
            ))
        return cls(Config(layer_configs=layer_configs))

    @property
    def hyper_connections(self):
        connections = []
        for layer in self.layers:
            connections.extend(layer.hyper_connections)
        return connections


def _required_right_pad(length: int, chunk_size: int, step: int):
    if length <= chunk_size:
        return chunk_size - length
    remainder = (length - chunk_size) % step
    return (- remainder) % step
# EOF