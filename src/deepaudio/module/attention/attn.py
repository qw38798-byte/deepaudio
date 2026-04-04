import warnings
from typing import Optional, Tuple

import torch
from torch import nn, Tensor
from einops import rearrange

from fla.layers.utils import pad_input, unpad_input
from fla.modules import RMSNorm, RotaryEmbedding
from fla.ops.utils.index import prepare_lens_from_mask

from deepaudio.protocol.module.attention import Cache


from .kernel import get_kernel, resolve_backend, KernelBackend


class Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 1,
        num_kv_heads: int = None,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        window_size: Optional[Tuple[int, int]] = None,
        rope_theta: Optional[float] = None,
        max_position_embeddings: Optional[int] = None,
        layer_idx: Optional[int] = None,
        *,
        causal: Optional[bool] = None,
        backend: KernelBackend | None = None,
        allow_kernel_fallback: bool = True,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        assert self.num_heads % self.num_kv_heads == 0, \
            f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
        self.num_kv_groups = num_heads // self.num_kv_heads
        assert self.hidden_size % self.num_heads == 0, \
            f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
        self.head_dim = hidden_size // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm

        if causal is None:
            warnings.warn("causal is not specified. Setting it to True.")
            causal = True
        self.causal = causal

        if rope_theta is None and self.causal:
            warnings.warn(
                "rope_theta is set to 10000 for causal attention"
            )
            rope_theta = 10000.

        self.window_size = window_size
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.layer_idx = layer_idx

        if self.head_dim > 256:
            warnings.warn("flash attention is not supported for head_dim > 256")
            backend = "torch"
        self.backend = resolve_backend(backend, allow_fallback=allow_kernel_fallback)
        self.kernel = get_kernel(self.backend, allow_fallback=False)

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=self.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_dim, bias=self.qkv_bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim, dtype=torch.float32)
            self.k_norm = RMSNorm(self.head_dim, dtype=torch.float32)

        if self.rope_theta is not None and self.rope_theta > 0:
            if self.head_dim % 2 != 0:
                raise ValueError(
                    f"head_dim ({self.head_dim}) must be divisible by 2, otherwise RoPE cannot be applied."
                )
            self.rotary = RotaryEmbedding(dim=self.head_dim, base=self.rope_theta)

        self.reset_parameters()

    def forward(
        self,
        q: Tensor,
        k: Optional[Tensor] = None,
        v: Optional[Tensor] = None,
        *,
        attention_mask: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        output_attentions: bool = False,
        prefill: bool = False,
        cu_seqlens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor] | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )
        # when q_len == 1, `causal=True` causes two behaviors:
        # 1. torch backend: q only attends to k[0]
        # 2. flash backend: whole k.
        # So, we need to set `causal=False` when q_len == 1

        if past_key_values is None or q.size(1) > 1:
            # q.size(1) > 1 means this is a pitch-level decode step
            causal = self.causal
        else:
            causal = prefill
        # causal = self.causal

        batch_size, q_len, _ = q.size()

        if k is None:
            k = q
        if v is None:
            v = q

        q = rearrange(self.q_proj(q), 'b t (h d) -> b t h d', d=self.head_dim)
        k = rearrange(self.k_proj(k), 'b t (h d) -> b t h d', d=self.head_dim)
        v = rearrange(self.v_proj(v), 'b t (h d) -> b t h d', d=self.head_dim)

        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        seqlen_offset, max_seqlen = 0, q_len

        if past_key_values is not None:
            seqlen_offset = past_key_values.get_seq_length(self.layer_idx)
            max_seqlen = q.shape[1] + seqlen_offset

            if attention_mask is not None:
                # to deliminate the offsets of padding tokens
                seqlen_offset = seqlen_offset + prepare_lens_from_mask(attention_mask) - attention_mask.shape[-1]
                max_seqlen = q.shape[1] + max(seqlen_offset)

        if self.max_position_embeddings is not None:
            max_seqlen = max(max_seqlen, self.max_position_embeddings)

        # Apply RoPE
        if self.use_rope:
            q, k = self.rotary(q, k, seqlen_offset=seqlen_offset, max_seqlen=max_seqlen, cu_seqlens=cu_seqlens)

        # Update (key, value)
        if past_key_values is not None:
            k = rearrange(k, 'b t h d -> b h t d')
            v = rearrange(v, 'b t h d -> b h t d')
            k, v = past_key_values.update(
                key_states=k,
                value_states=v,
                layer_idx=self.layer_idx,
            )
            k = rearrange(k, 'b h t d -> b t h d', d=self.head_dim)
            v = rearrange(v, 'b h t d -> b t h d', d=self.head_dim)

        # Contains at least one padding token in the sequence
        if attention_mask is not None:
            if q.shape[1] == 1 and self.window_size is not None:
                attention_mask = attention_mask[:, -self.window_size:]

            q, (k, v), indices_q, cu_seqlens, max_seq_lens = unpad_input(q, (k, v), attention_mask, q_len)
            cu_seqlens_q, cu_seqlens_k = cu_seqlens
            max_seqlen_q, max_seqlen_k = max_seq_lens
            o = self.kernel.attn_varlen_func(
                q, k, v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                causal=causal,
                window_size=(-1, -1) if self.window_size is None else self.window_size,
            )
            o = pad_input(o, indices_q, batch_size, q_len)
        elif cu_seqlens is not None:
            o = self.kernel.attn_varlen_func(
                q.squeeze(0), k.squeeze(0), v.squeeze(0),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=causal,
                window_size=(-1, -1) if self.window_size is None else self.window_size,
            ).unsqueeze(0)
        else:
            o = self.kernel.attn_func(
                q, k, v,
                causal=causal,
                window_size=(-1, -1) if self.window_size is None else self.window_size,
            )
        o = o.reshape(batch_size, q_len, -1)
        o = self.o_proj(o)

        if not output_attentions:
            attentions = None

        return o, attentions, past_key_values

    @property
    def use_rope(self):
        return self.rope_theta is not None

    @torch.no_grad()
    def reset_parameters(self):
        for name, p in self.named_parameters():
            if "weight" in name:
                p.normal_(mean=0.0, std=0.02)
            elif "bias" in name:
                p.zero_()
# EOF
