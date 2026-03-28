from typing import Any, Dict, Literal, Optional, Tuple

import torch
from torch import Tensor, nn

from deepaudio.module.norm import NormType
from deepaudio.module.attention import KernelBackend
from deepaudio.module.embedding import TemporalEmbedding
from deepaudio.module.projector import Projector
from deepaudio.model.transformer.frame import FrameLevelTransformer
from deepaudio.model.transformer.encoder import TransformerEncoder


class FlowMatchingTransformer(nn.Module):
    """Flow-matching backbone with local/global transformer blocks."""

    def __init__(
        self,
        input_size: int = 256,
        hidden_size: int = 1024,
        local_layers: int = 4,
        global_chunk_sizes: Tuple[int, ...] = (4,),
        global_steps: Optional[Tuple[int | None, ...]] = None,
        aggregation: Literal["first", "mean"] = "mean",
        norm_type: NormType | str = NormType.RMS,
        causal: bool = False,
        num_heads: int = 8,
        num_kv_heads: int | None = None,
        rope_theta: float | None = 10000.0,
        expansion_rate: Optional[int] = None,
        dynamic_hc: bool = False,
        use_mhc: bool = False,
        use_prompt: bool = True,
        prompt_with_attention: bool = False,
        num_embeddings: Optional[int] = None,
        num_groups: Optional[Tuple[int, ...]] = None,
        deep_embed_level: int = 1,
        padding_idx: Optional[int] = None,
        backend: KernelBackend = KernelBackend.AUTO,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.input_proj = Projector.from_kwargs(
            in_features=input_size,
            out_features=hidden_size,
        )
        self.output_proj = Projector.from_kwargs(
            in_features=hidden_size,
            out_features=input_size,
        )

        self.time_embed = TemporalEmbedding(
            hidden_size=hidden_size,
            t_max=1.0,
        )
        self.prompt_proj = nn.LazyLinear(hidden_size)

        self.global_transformer = FrameLevelTransformer.from_kwargs(
            hidden_size=hidden_size,
            chunk_sizes=global_chunk_sizes,
            steps=global_steps,
            aggregation=aggregation,
            norm_type=norm_type,
            causal=causal,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            use_prompt=use_prompt,
            num_embeddings=num_embeddings,
            num_groups=num_groups,
            deep_embed_level=deep_embed_level,
            padding_idx=padding_idx,
            backend=backend,
        )

        self.local_transformer = TransformerEncoder.from_kwargs(
            num_layers=local_layers,
            hidden_size=hidden_size,
            norm_type=norm_type,
            causal=causal,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            expansion_rate=expansion_rate,
            dynamic_hc=dynamic_hc,
            use_mhc=use_mhc,
            use_prompt=use_prompt,
            prompt_with_attention=prompt_with_attention,
            num_embeddings=num_embeddings,
            num_groups=num_groups,
            deep_embed_level=deep_embed_level,
            padding_idx=padding_idx,
            backend=backend,
        )

    def forward(
        self,
        x: Tensor,  # (B, T, D_in)
        t: Tensor,  # (B,)
        prompt: Tensor | None = None,  # (B, L, D_prompt) | (B, D_prompt)
        indices: Tensor | None = None,
        past_key_values: Dict[str, Any] | None = None,
    ) -> Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected `x` shape (B, T, D), got {tuple(x.shape)}.")
        if t.dim() != 1:
            if x.size(0) != 1:
                raise ValueError(f"Expected `t` shape (B,), got {tuple(t.shape)}.")
            else:
                t = t.unsqueeze(0).expand(x.size(0))
        if t.size(0) != x.size(0):
            raise ValueError(
                f"Batch mismatch between x ({x.size(0)}) and t ({t.size(0)})."
            )

        h = self.input_proj(x)

        prompt_h = None
        if prompt is not None:
            if prompt.dim() == 2:
                prompt = prompt.unsqueeze(1)
            if prompt.dim() != 3:
                raise ValueError(
                    f"Expected `prompt` shape (B, L, Dp) or (B, Dp), got {tuple(prompt.shape)}."
                )
            time_h = self.time_embed.forward(t)[:, None, :].expand(-1, prompt.size(1), -1)
            prompt_h = torch.cat([prompt, time_h], dim=-1)
            prompt_h = self.prompt_proj(prompt_h)

        local_cache = None
        global_cache = None
        if past_key_values is not None:
            local_cache = past_key_values.get("local")
            global_cache = past_key_values.get("global")

        h = self.global_transformer.forward(
            h,
            prompt=prompt_h,
            indices=indices,
            past_key_values=global_cache,
        )

        h = self.local_transformer.forward(
            h,
            prompt=prompt_h,
            indices=indices,
            past_key_values=local_cache,
        )
        return self.output_proj(h)
