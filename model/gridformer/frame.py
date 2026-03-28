from dataclasses import dataclass, asdict, field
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
from deepaudio.utils.random import RandomProjection

from .config import HyperConnectionConfig, AttentionConfig
from .utils import FFN


@dataclass
class LayerConfig:
    hidden_size: int
    chunk_size: int = 4
    step: Optional[int] = None
    aggregation: Literal["first", "mean"] = "first"
    norm_type: NormType | str = NormType.RMS
    attn_config: AttentionConfig = field(default_factory=AttentionConfig)
    hc_config: HyperConnectionConfig = field(default_factory=HyperConnectionConfig)
    use_prompt: bool = False
    num_deep_embeddings: Optional[int] = None
    deep_embed_level: int = 1

    def __post_init__(self):
        if self.step is None:
            self.step = self.chunk_size


class Layer(nn.Module):
    def __init__(self, config: LayerConfig, *, layer_idx: int = None):
        super().__init__()

        self.config = config
        self.hidden_size = config.hidden_size
        self.chunk_size = config.chunk_size
        self.step = config.step
        self.aggregation = config.aggregation
        self.use_prompt = config.use_prompt

        if self.chunk_size <= 0:
            raise ValueError(f"`chunk_size` must be positive, got {self.chunk_size}.")
        if self.step <= 0:
            raise ValueError(f"`step` must be positive, got {self.step}.")
        if self.aggregation not in {"first", "mean"}:
            raise ValueError(f"Unsupported aggregation={self.aggregation}")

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
            **asdict(config.hc_config)
        )

        self.attn = HyperConnection(
            Attention(
                hidden_size=self.hidden_size,
                causal=True,
                rope_theta=10000.,
                layer_idx=layer_idx,
                **asdict(config.attn_config)
            ),
            prenorm=Norm(config.norm_type, self.hidden_size),
            hidden_size=self.hidden_size,
            **asdict(config.hc_config)
        )

        if self.use_prompt:
            self.prompt_proj = Projector.from_kwargs(
                in_features=self.hidden_size,
                out_features=self.hidden_size
            )

            self.cross_attn = HyperConnection(
                Attention(
                    hidden_size=self.hidden_size,
                    causal=False,
                    rope_theta=None,
                    **asdict(config.attn_config),
                ),
                prenorm=Norm(config.norm_type, self.hidden_size),
                hidden_size=self.hidden_size,
                **asdict(config.hc_config)
            )

        self.proj = HyperConnection(
            FFN(self.hidden_size, config.num_deep_embeddings, config.deep_embed_level),
            prenorm=Norm(config.norm_type, self.hidden_size),
            hidden_size=self.hidden_size,
            **asdict(config.hc_config)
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
        feature_map: Tensor,
        prompt: Tensor | None,
        indices: Tensor | None = None,
        past_key_values: Cache | None = None,
    ):
        """
        Args:
            feature_map (Tensor): `B x T x K x D`
            prompt (Tensor): `B x T x K`
            indices (Optional[Tensor]): `B x L`

        Returns:
            Tensor with the same shape as input.
        """
        if past_key_values is not None and not self.is_causal:
            raise ValueError("Is not causal.")

        input_t = feature_map.size(1)
        pad_t = _required_right_pad(input_t, self.chunk_size, self.step)
        if pad_t > 0:
            pad = feature_map.new_zeros(*feature_map.shape[:1], pad_t, *feature_map.shape[2:])
            feature_map = torch.cat([feature_map, pad], dim=1)

        x_unf = self._unfold(feature_map) # B x n_chunks x C x chunk_size
        x_unf = x_unf.movedim(-1, -2) # B x n_chunks x chunk_size x C
        x_unf: Tensor = self.mixer(x_unf) # B x n_chunks x chunk_size x C

        if self.aggregation == "first":
            # causal chunk aggregation: each chunk state only depends on its first token
            pitch = x_unf[:, :, 0] # B x n_chunks x C
        else:
            # non-causal chunk aggregation (legacy behavior)
            pitch = x_unf.mean(dim=-2) # B x n_chunks x C
        pitch, *_ = self.attn.forward(pitch, past_key_values=past_key_values) # B x n_chunks x C

        if prompt is not None:
            prompt = self.prompt_proj(prompt)
            # prompt = HyperConnection.expand(prompt, self.config.hc_config.expansion_rate)
            pitch, *_ = self.cross_attn.forward(pitch, prompt, prompt)

        pitch: Tensor = self.proj.forward(pitch, indices=indices) # B x n_chunks x C
        x_unf = repeat(pitch.unsqueeze(dim=-2), "b n 1 c -> b n t c", t=self.chunk_size)
        x_unf = x_unf.movedim(-2, -1) # B x n_chunks x C x chunk_size
        x = self._fold(x_unf)
        if pad_t > 0:
            x = x[:, :input_t]
        return feature_map + x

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
    num_embeddings: int
    groups: int
    layer_configs: List[LayerConfig]
    share_random_proj: bool = False

    def __post_init__(self):
        self.is_causal = self._is_causal()

    @property
    def num_layers(self):
        return len(self.layer_configs)

    def _is_causal(self):
        chunk_size = [config.chunk_size for config in self.layer_configs]
        step = [config.step for config in self.layer_configs]

        all_is_causal = all([chunk == step for chunk, step in zip(chunk_size, step)])
        if not all_is_causal:
            return False
        # Hierarchical chunking requires boundary alignment across layers.
        # Enforce a divisible chain, e.g. 8 -> 4 -> 2 is valid, 8 -> 6 -> 2 is invalid.
        for i in range(1, len(chunk_size)):
            prev_c = chunk_size[i - 1]
            cur_c = chunk_size[i]
            if prev_c % cur_c != 0 and cur_c % prev_c != 0:
                return False
        return True


class FrameTransformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()

        self.config = config
        self.is_causal = config.is_causal
        layer_config = config.layer_configs[0]
        self.expansion_rate = layer_config.hc_config.expansion_rate
        self.hidden_size = layer_config.hidden_size
        self.use_prompt = layer_config.use_prompt
        self.use_deep_embed = layer_config.num_deep_embeddings is not None
        self.share_random_proj = config.share_random_proj

        layers = []
        random_projs = []
        for i, layer_config in enumerate(config.layer_configs):
            layers.append(Layer(layer_config, layer_idx=i))
            if layer_config.num_deep_embeddings is not None and not self.share_random_proj:
                random_projs.append(RandomProjection(
                    num_embeddings=config.num_embeddings,
                    groups=config.groups * layer_config.step,
                    num_buckets=layer_config.num_deep_embeddings,
                ))
        self.layers: List[Layer] = nn.ModuleList(layers)

        if self.use_deep_embed:
            if self.share_random_proj:
                if len(set([layer_config.step for layer_config in config.layer_configs ])) > 1:
                    raise ValueError(
                        "If `share_random_proj` is True, all layers must have the same `step`."
                    )
                self.random_proj = RandomProjection(
                    num_embeddings=config.num_embeddings,
                    groups=config.groups * config.layer_configs[0].step,
                    num_buckets=config.layer_configs[0].num_deep_embeddings,
                )
            else:
                self.random_projs = nn.ModuleList(random_projs)

        if self.use_prompt:
            self.prompt_proj = nn.LazyLinear(self.hidden_size)


    def forward(
        self,
        hidden_state: Tensor,
        prompt: Tensor | None = None,
        grid_indices: Tensor | None = None,
        past_key_values: Cache | None = None
    ):
        if past_key_values is not None and not self.is_causal:
            raise ValueError("Current configuration is not causal.")

        hidden_state = HyperConnection.expand(hidden_state, self.expansion_rate)

        if prompt is not None:
            prompt = self.prompt_proj(prompt)

        indices = None

        if self.use_deep_embed and self.share_random_proj:
            indices = rearrange(
                grid_indices,
                "b (t s) g -> b t (s g)",
                s=self.config.layer_configs[0].step
            )
            indices = self.random_proj(indices)

        for i, layer in enumerate(self.layers):
            if self.use_deep_embed and not self.share_random_proj:
                indices = rearrange(
                    grid_indices,
                    "b (t s) g -> b t (s g)",
                    s=layer.step
                )
                indices = self.random_projs[i](indices)

            hidden_state = layer.forward(
                hidden_state,
                indices=indices,
                prompt=prompt,
                past_key_values=past_key_values
            )

        hidden_state = HyperConnection.reduce(hidden_state, self.expansion_rate)
        return hidden_state

    @classmethod
    def config_from_kwargs(
        cls,
        num_embeddings: int,
        groups: int,
        hidden_size: int,
        chunk_sizes: Tuple[int] = (4,),
        steps: Tuple[int | None] = None,
        aggregation: Literal["first", "mean"] = "mean",
        norm_type: NormType | str = NormType.RMS,
        num_heads: int = 16,
        num_kv_heads: int | None = None,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = False,
        num_deep_embeddings: Optional[int] = None,
        share_random_proj: bool = False,
        deep_embed_level: int = 1,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        if steps is None:
            steps = (None, ) * len(chunk_sizes)

        attn_config = AttentionConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            backend=backend,
        )

        hc_config = HyperConnectionConfig(
            expansion_rate=expansion_rate,
            dynamic=dynamic_hc,
            manifold_constrained=use_mhc,
        )

        layer_configs = []
        for chunk_size, step in zip(chunk_sizes, steps):
            layer_configs.append(LayerConfig(
                hidden_size=hidden_size,
                chunk_size=chunk_size,
                step=step,
                aggregation=aggregation,
                norm_type=norm_type,
                attn_config=attn_config,
                hc_config=hc_config,
                use_prompt=use_prompt,
                num_deep_embeddings=num_deep_embeddings,
                deep_embed_level=deep_embed_level,
            ))
        return Config(
            num_embeddings=num_embeddings,
            groups=groups,
            layer_configs=layer_configs,
            share_random_proj=share_random_proj,
        )

    @classmethod
    def from_kwargs(cls, *args, **kwargs):
        config = cls.config_from_kwargs(*args, **kwargs)
        return cls(config)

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
