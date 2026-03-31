from typing import Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrizations
from torch import Tensor
from einops import rearrange, reduce

from deepaudio.module.projector import ExpertType, Projector


@dataclass
class VQConfig:
    dim: int
    codebook_size: int
    codebook_dim: Optional[int] = None
    expert_type = ExpertType.LINEAR
    weight_norm: bool = False
    scale_grad_by_freq: bool = False
    enable_ema: bool = False
    decay: float = 0.99

    def __post_init__(self):
        if self.codebook_dim is None:
            self.codebook_dim = self.dim

        self.expert_type = str(self.expert_type)


@dataclass(eq=False)
class LossDict:
    commitment: Tensor
    codebook: Tensor


class VectorQuantizer(nn.Module):
    """
    Implementation of VqType similar to Karpathy's repo: https://github.com/karpathy/deep-vector-quantization

    Additionally uses following tricks from Improved VQGAN (https://arxiv.org/pdf/2110.04627.pdf):
    - Factorized codes: Perform nearest neighbor lookup in low-dimensional space
        for improved codebook usage
    - l2-normalized codes: Converts euclidean distance to cosine similarity which
        improves training stability
    """
    def __init__(
        self,
        config: VQConfig,
        **projector_kwargs
    ):
        super().__init__()

        self.config = config

        if config.dim != config.codebook_dim:
            project_in = Projector.from_kwargs(
                in_features=config.dim,
                out_features=config.codebook_dim,
                expert_type=config.expert_type,
                **projector_kwargs
            )
            project_out = Projector.from_kwargs(
                in_features=config.codebook_dim,
                out_features=config.dim,
                expert_type=config.expert_type,
                **projector_kwargs
            )
        else:
            project_in = nn.Identity()
            project_out = nn.Identity()

        if config.weight_norm:
            if not isinstance(project_in, nn.Identity):
                project_in = parametrizations.weight_norm(project_in)
            if not isinstance(project_out, nn.Identity):
                project_out = parametrizations.weight_norm(project_out)

        self.project_in = project_in
        self.project_out = project_out

        self.codebook = nn.Embedding(
            config.codebook_size,
            config.codebook_dim,
            scale_grad_by_freq=config.scale_grad_by_freq
        )

        if self.enable_ema:
            self.code_counter = nn.Buffer(torch.zeros(config.codebook_size))
            self.code_sum = nn.Buffer(torch.zeros(config.codebook_size, config.codebook_dim))
            self.codebook.weight.requires_grad = False

        # Initialize codebook weights
        self._init_codebook()

    def _init_codebook(self):
        """Initialize codebook weights"""
        with torch.no_grad():
            nn.init.normal_(self.codebook.weight, mean=0.0, std=1.0)

    @property
    def enable_ema(self):
        return self.config.enable_ema

    @property
    def decay(self):
        return self.config.decay

    def forward(self, z: Tensor):
        """ Quantization `z_q` occurs in a lower-dimensions space `z_e`,
        therefore `loss_dict` should be computed in advance.

        Parameters
        ----------
        - z (Tensor): (..., d)

        Returns
        -------
        - z_q (Tensor): (..., d)
        - codes (Tensor): (...,)
        - loss_dict (LossDict | None):
            - commitment: z_e - z_q.detach()
            - codebook: z_q - z_e.detach()
        """
        # Factorized codes (ViT-VQGAN) Project input into low-dimensional space
        z_e: Tensor = self.project_in(z)  # ... d
        z_q, indices = self.latents_to_codes(z_e) # ... d', ...

        if self.config.enable_ema:
            if self.training:
                encodings = F.one_hot(indices, self.config.codebook_size).float() # ..., N
                counter = reduce(encodings, "... n -> n", "sum")

                self.code_counter.mul_(self.decay).add_(counter, alpha=1-self.decay)
                code_sum = torch.einsum("... n, ... d -> n d", encodings, z_q)
                self.code_sum.mul_(self.decay).add_(code_sum, alpha=1-self.decay)

                n = self.code_counter.sum()
                counter = self.code_counter / (self.config.codebook_size * 1e-5 + n) * n
                self.codebook.weight.data.copy_(self.code_sum / (1e-5 + counter[:, None]))

            loss_dict = None
        else:
            commitment_loss = F.mse_loss(z_e, z_q.detach(), reduction="none")
            codebook_loss = F.mse_loss(z_q, z_e.detach(), reduction="none")
            func = lambda x: reduce(x, "b ... -> b", "mean")
            loss_dict = LossDict(
                commitment=func(commitment_loss),
                codebook=func(codebook_loss),
            )

        # Straight-Through Estimator
        z_q = z_e + (z_q - z_e).detach()

        z_q: Tensor = self.project_out(z_q) # ... d

        return z_q, indices, loss_dict

    def indices_to_codes(self, indices: Tensor, project: bool = True) -> Tensor:
        """Convert indices to codes"""
        codes = self.codebook(indices)
        if project:
            codes = self.project_out(codes)
        return codes

    def latents_to_codes(self, x: Tensor):
        """Convert latents to quantized codes and indices"""
        need_squeeze = False
        if x.ndim == 2:
            x = x.unsqueeze(1)
            need_squeeze = True

        packed_shape = x.size()[1:-1]
        x = rearrange(x, "b ... d -> b (...) d")
        codebook = self.codebook.weight  # codebook: (N x D)

        # L2 normalize encodings and codebook (ViT-VQGAN)
        x = F.normalize(x, dim=-1)
        codebook = F.normalize(codebook, dim=-1)

        # Compute euclidean distance with codebook
        dist = torch.cdist(x, codebook[None, :, :], p=2) # b (...) n
        indices = dist.argmin(dim=-1) # b (...)
        indices = indices.view(-1, *packed_shape) # (b ...)

        if need_squeeze:
            indices = indices.squeeze(1)

        z_q = self.codebook(indices)
        return z_q, indices
# EOF