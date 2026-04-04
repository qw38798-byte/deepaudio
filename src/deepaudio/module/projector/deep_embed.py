from dataclasses import dataclass

import torch
from torch import nn, Tensor


@dataclass
class DeepEmbedConfig:
    # embedding_dim
    num_embeddings: int | None = None
    num_groups: int | None = None
    padding_idx: int | None = None


class DeepEmbed(nn.Module):
    """Embedding module with optional grouped-index composition.

    When `num_groups` is provided, the last `len(num_groups)` dimensions of
    `indices` are interpreted as grouped categorical indices, each group using
    an independent embedding table slice. Group embeddings are concatenated and
    projected back to `embedding_dim`.
    """

    def  __init__(
        self,
        embedding_dim: int,
        num_embeddings: int,
        num_groups: int | None = None,
        padding_idx: int | None = None,
    ):
        """
        Args:
            num_embeddings: Number of embeddings per group.
            embedding_dim: Output embedding dimension.
            num_groups: Optional grouped index shape. If set, input indices must
                end with exactly this shape.
        """
        super().__init__()

        self.num_groups = num_groups
        self.padding_idx = padding_idx

        if self.num_groups is not None:
            self.basis = nn.Buffer(
                torch.arange(num_groups) * num_embeddings,
            )
            self.proj = nn.Linear(embedding_dim * num_groups, embedding_dim)
            num_embeddings = num_embeddings * num_groups

        self.embed = nn.Embedding(num_embeddings, embedding_dim, padding_idx=self.padding_idx)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        if self.num_groups is None:
            self.embed.weight.fill_(1.)
        else:
            self.proj.weight.fill_(0.)
            self.proj.bias.fill_(1.)
            self.embed.weight.fill_(0.)

    def forward(self, indices: Tensor):
        """Embed indices.

        Args:
            indices: If `num_groups` is None, shape `(...)`.
                If `num_groups` is set, shape must be `..., num_groups`.

        Returns:
            Tensor with shape `(..., embedding_dim)`.
        """
        if self.num_groups is not None:
            if indices.size(-1) != self.num_groups:
                raise ValueError(
                    f"indices is expected to (..., {self.num_groups}), got: {tuple(indices.shape)}."
                )

            if self.padding_idx is not None:
                pad_mask = (indices == self.padding_idx)
                indices = indices + self.basis
                indices[pad_mask] = self.padding_idx
            else:
                indices = indices + self.basis

            emb = self.embed(indices) # ..., num_groups, embedding_dim
            emb: Tensor = emb.flatten(-2) # ..., embedding_dim
            emb = self.proj(emb)
        else:
            emb = self.embed(indices) # ..., embedding_dim
        return emb
