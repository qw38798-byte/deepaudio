# Modified from: https://github.com/lucidrains/rotary-embedding-torch/blob/main/rotary_embedding_torch/rotary_embedding_torch.py
from typing import Literal, List, Optional
from dataclasses import dataclass, field

import torch
from torch.amp import autocast
from torch.nn import Module
from torch import nn, einsum, broadcast_tensors, is_tensor, tensor, Tensor
from einops import rearrange, repeat


# helper functions

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

# broadcat, as tortoise-tts was using it

def broadcat(tensors: List[Tensor], dim = -1):
    broadcasted_tensors = broadcast_tensors(*tensors)
    return torch.cat(broadcasted_tensors, dim = dim)

def slice_at_dim(t: Tensor, dim_slice: slice, *, dim):
    dim += (t.ndim if dim < 0 else 0)
    colons = [slice(None)] * t.ndim
    colons[dim] = dim_slice
    return t[tuple(colons)]

# rotary embedding helper functions

def rotate_half(x: Tensor):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')


@dataclass(eq=False)
class RotaryConfig:
    """
    Args:
        dim (int): Feature dimension (must be even)
        theta (float): Base frequency for rotation angles
        max_freq (float): Maximum frequency for pixel mode
        use_xpos (bool): Whether to use XPos scaling extension
        cache_max_seq_len (int): Maximum sequence length for caching
        learned_freq (bool): Whether frequencies are learnable parameters
        freqs_for (str): Frequency mode - 'lang', 'pixel', or 'constant'
    """
    dim: int
    freqs_for:  Literal['lang', 'pixel', 'constant'] = "lang"
    custom_freqs: Optional[Tensor] = None
    theta: float = 10000.
    max_freq: int = 10
    num_freqs: int = 1
    learned_freq: bool = False
    use_xpos: bool = False
    xpos_scale_base: int = 512
    interpolate_factor: float = 1.
    theta_rescale_factor: float = 1.
    seq_before_head_dim: bool = False
    cache_if_possible: bool = True
    cache_max_seq_len: int = 8192
    default_seq_dim: int = field(init=False)
    def __post_init__(self):
        assert self.interpolate_factor >= 1.

        self.default_seq_dim = -3 if self.seq_before_head_dim else -2


class RotaryEmbedding(Module):
    """
    Rotary Position Embedding (RoPE) - A deterministic positional encoding mechanism.

    Unlike traditional position embeddings that use learnable parameters and additive operations,
    RoPE applies deterministic rotational transformations to encode positional information.

    Key Differences from Traditional Embeddings:
    - No learnable parameters: Uses mathematical formulas based on position and frequency
    - Rotational transformation: Applies rotation matrices instead of additive embeddings
    - Relative position awareness: Naturally encodes relative distances between tokens
    - Length extrapolation: Can handle sequences longer than training length

    Mathematical Foundation:
    For position m and dimension pair (2i, 2i+1), RoPE applies rotation by angle θ = m/10000^(2i/d):
    [x_2i, x_2i+1] -> [x_2i*cos(θ) - x_2i+1*sin(θ), x_2i*sin(θ) + x_2i+1*cos(θ)]

    Features:
    - Standard RoPE: Basic rotational encoding with configurable base frequency
    - XPos extension: Position-dependent scaling for improved length extrapolation
    - Caching: Optimized computation for repeated position encodings
    - Multiple frequency modes: Support for language, pixel, and custom frequency patterns

    Note:
        The name "embedding" is retained for historical compatibility and API consistency,
        but this implementation contains no embedding layers or learnable positional parameters.
        It performs purely deterministic geometric transformations on input features.
    """
    def __init__(self, config: RotaryConfig):
        super().__init__()
        self.config = config

        self.theta = config.theta * config.theta_rescale_factor ** (config.dim / (config.dim - 2))

        if exists(config.custom_freqs):
            freqs = config.custom_freqs
        else:
            match config.freqs_for:
                case 'lang':
                    freqs = 1. / (self.theta ** (torch.arange(0, config.dim, 2)[:(config.dim // 2)].float() / config.dim))
                case 'pixel':
                    freqs = torch.linspace(1., config.max_freq / 2, config.dim // 2) * torch.pi
                case 'constant':
                    freqs = torch.ones(config.num_freqs).float()

        self.cached_freqs = nn.Buffer(torch.zeros(config.cache_max_seq_len, config.dim))
        self.cached_freqs_seq_len = 0

        if config.learned_freq:
            self.freqs = nn.Parameter(freqs)
        else:
            self.freqs = nn.Buffer(freqs)

        scale = (torch.arange(0, config.dim, 2) + 0.4 * config.dim) / (1.4 * config.dim)
        self.scale_base = config.xpos_scale_base
        self.scale = nn.Buffer(scale)
        self.cached_scales = nn.Buffer(torch.zeros(config.cache_max_seq_len, config.dim))
        self.cached_scales_seq_len = 0

    @autocast('cuda', enabled = False)
    def apply_rotary_emb(
        self,
        freqs: Tensor,
        x: Tensor,
        start_index: int = 0,
        scale: float = 1.,
    ):
        # 保持原样
        seq_len = x.size(self.config.default_seq_dim)

        freqs = slice_at_dim(freqs, slice(-seq_len, None), dim = 0)

        rot_dim = freqs.size(-1)
        end_index = start_index + rot_dim

        assert rot_dim <= x.size(-1), f'feature dimension {x.size(-1)} is not of sufficient size to rotate in all the positions {rot_dim}'

        # Split t into three parts: left, middle (to be transformed), and right
        x_left = x[..., :start_index]
        x_middle = x[..., start_index:end_index]
        x_right = x[..., end_index:]

        # Apply rotary embeddings without modifying t in place
        t_transformed = (x_middle * freqs.cos() * scale) + (rotate_half(x_middle) * freqs.sin() * scale)

        return torch.cat((x_left, t_transformed, x_right), dim=-1)

    def apply_learned_rotations(
        self,
        rotations: Tensor,
        x: Tensor,
        start_index: Tensor = 0,
        freq_ranges: Tensor = None
    ):
        # 保持原样
        if exists(freq_ranges):
            rotations = einsum('..., f -> ... f', rotations, freq_ranges)
            rotations = rearrange(rotations, '... r f -> ... (r f)')

        rotations = repeat(rotations, '... n -> ... (n r)', r = 2)
        return self.apply_rotary_emb(rotations, x, start_index = start_index)

    @property
    def device(self):
        return self.cached_freqs.device

    def rotate_queries_or_keys(self, x: Tensor, offset: int = 0, scale: Tensor = None):
        seq_len = x.size(self.config.default_seq_dim)

        assert not self.config.use_xpos, \
            'you must use `.rotate_queries_and_keys` method instead " \
            "and pass in both queries and keys, " \
            "for length extrapolatable rotary embeddings.'

        pos = self.get_pos(seq_len, offset = offset)

        freqs = self.get_freqs(pos, offset = offset)

        if self.config.seq_before_head_dim:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return self.apply_rotary_emb(freqs, x, scale = default(scale, 1.))

    def rotate_queries_with_cached_keys(self, q: Tensor, k: Tensor, offset: int = 0):
        q_len, k_len = q.size(self.config.default_seq_dim), k.size(self.config.default_seq_dim)
        assert q_len <= k_len

        q_scale = k_scale = 1.

        if self.config.use_xpos:
            pos = self.get_pos(k_len)
            q_scale = self.get_scale(pos[-q_len:])
            k_scale = self.get_scale(pos)

        rotated_q = self.rotate_queries_or_keys(q, scale = q_scale, offset = k_len - q_len + offset)
        rotated_k = self.rotate_queries_or_keys(k, scale = k_scale ** -1, offset = 0)

        return rotated_q, rotated_k

    def rotate_queries_and_keys(self, q: Tensor, k: Tensor):
        seq_len = q.size(self.config.default_seq_dim)

        seq = self.get_pos(seq_len)

        freqs = self.get_freqs(seq, seq_len = seq_len)
        scale = self.get_scale(seq, seq_len = seq_len)

        if self.config.seq_before_head_dim:
            freqs = rearrange(freqs, 'n d -> n 1 d')
            scale = rearrange(scale, 'n d -> n 1 d')

        rotated_q = self.apply_rotary_emb(freqs, q, scale = scale)
        rotated_k = self.apply_rotary_emb(freqs, k, scale = scale ** -1)

        return rotated_q, rotated_k

    def get_pos(self, seq_len: int, offset: int = 0):
        return (torch.arange(seq_len, device=self.device) + offset) / self.config.interpolate_factor

    @autocast('cuda', enabled = False) #! Maintain precison
    def get_freqs(
        self,
        pos: Tensor,
        offset = 0,
        *,
        seq_len: int = None
    ):
        if seq_len is None:
            seq_len = pos.size(0)

        should_cache = (
            self.config.cache_if_possible and
            self.config.freqs_for == 'lang' and
            not self.config.learned_freq
        )

        if should_cache and (offset + seq_len) <= self.cached_freqs_seq_len:
            # Taken from cache
            return self.cached_freqs[offset:(offset + seq_len)].detach()

        else:
            # Computed on-fly
            freqs = self.freqs

            freqs = einsum('..., f -> ... f', pos, freqs)
            freqs = repeat(freqs, '... n -> ... (n r)', r = 2)

            if should_cache and offset == 0:
                self.cached_freqs[:seq_len] = freqs.detach()
                self.cached_freqs_seq_len = seq_len

            return freqs

    def get_scale(
        self,
        t: Tensor,
        offset = 0,
        *,
        seq_len: int = None
    ):
        if seq_len is None:
            seq_len = t.size(self.config.default_seq_dim)

        if self.config.cache_if_possible and exists(self.cached_scales) and \
            (seq_len + offset) <= self.cached_scales_seq_len:
            return self.cached_scales[offset:(offset + seq_len)]

        else:
            power = (t - len(t) // 2) / self.scale_base
            scale = self.scale ** rearrange(power, 'n -> n 1')
            scale = repeat(scale, 'n d -> n (d r)', r = 2)

            if self.config.cache_if_possible and offset == 0:
                self.cached_scales[:seq_len] = scale.detach()
                self.cached_scales_seq_len = seq_len

            return scale

    def get_axial_freqs(
        self,
        *dims,
        offsets: (
            tuple[int | float, ...] |
            Tensor |
            None
        ) = None
    ):
        # 保持原样
        Colon = slice(None)
        all_freqs = []

        # handle offset

        if exists(offsets):
            if not is_tensor(offsets):
                offsets = tensor(offsets)

            assert len(offsets) == len(dims)

        for ind, dim in enumerate(dims):

            offset = 0
            if exists(offsets):
                offset = offsets[ind]

            if self.config.freqs_for == 'pixel':
                pos = torch.linspace(-1, 1, steps = dim, device = self.device)
            else:
                pos = torch.arange(dim, device = self.device)

            pos = pos + offset

            freqs = self.get_freqs(pos, seq_len = dim)

            all_axis = [None] * len(dims)
            all_axis[ind] = Colon

            new_axis_slice = (Ellipsis, *all_axis, Colon)
            all_freqs.append(freqs[new_axis_slice])

        # concat all freqs
        all_freqs = broadcast_tensors(*all_freqs)
        return torch.cat(all_freqs, dim = -1)

    def forward(self, x, offset: int = 0):
        return self.rotate_queries_or_keys(x, offset=offset)

    @classmethod
    def from_kwargs(
        cls,
        dim: int,
        theta: float = 10000.,
    ):
        config = RotaryConfig(
            dim=dim,
            theta=theta
        )
        return cls(config)
# EOF