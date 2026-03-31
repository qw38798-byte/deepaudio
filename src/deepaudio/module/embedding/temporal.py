import math
import warnings

import torch
from torch import nn, Tensor

from ..projector import Projector


def timestep_embedding(timesteps: Tensor, dim: int, max_period: float = 10000.0):
    """
    Build sinusoidal timestep embeddings.

    Args:
        timesteps: Time tensor of shape `(B,)` or scalar.
        dim: Embedding dimension. Must be even.
        max_period: Controls the lowest frequency in the log-spaced frequency grid.

    Returns:
        Tensor of shape `(B, dim)` containing `[cos, sin]` features.
    """
    assert dim % 2 == 0 # TODO: add support for odd dim
    if timesteps.dim() == 0:
        timesteps = timesteps[None]
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=timesteps.dtype) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    return embedding


class TemporalEmbedding(nn.Module):
    """
    Temporal embedding module with optional bounded-time normalization.

    This module first converts time values to sinusoidal embeddings, then maps
    them through a configurable projector.

    API:
        - Input: `time_step` tensor of shape `(B,)` (or broadcast-compatible 1D tensor).
        - Output: embedding tensor of shape `(B, hidden_size)`.

    Notes:
        - If `t_max` is provided, input time is rescaled from `[0, t_max]` to
          `[0, max_period]` before sinusoidal encoding.
        - If `t_max` is not provided, legacy behavior is kept and a warning is emitted.
    """
    def __init__(
        self,
        hidden_size: int,
        max_period: float = 10000.0,
        t_max: float | None = None,
        **projector_kwargs,
    ):
        """
        Args:
            hidden_size: Output embedding size and sinusoidal embedding size.
            max_period: Frequency scale parameter for sinusoidal embedding.
            t_max: Optional maximum timestep value. When set, time is normalized
                by `time_step * (max_period / t_max)` before embedding.
            **projector_kwargs: Extra kwargs passed to `Projector.from_kwargs`.
        """
        super().__init__()

        self.hidden_size = hidden_size
        # `max_period` controls the log-spaced frequency grid used by sinusoidal embedding.
        self.max_period = max_period
        # Optional max value of input t (assuming t in [0, t_max]); used for runtime scaling.
        self.t_max = t_max

        if self.t_max is None:
            # Keep legacy behavior when range is unknown, but surface a hint for bounded-time inputs.
            warnings.warn(
                "`t_max` is not specified for TemporalEmbedding. "
                "Using raw `time_step` values with default sinusoidal scale; "
                "if your t has bounded range (e.g. [0, 1]), pass `t_max` for better frequency coverage.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif self.t_max <= 0:
            raise ValueError(f"`t_max` must be positive, got {self.t_max}.")

        self.projector = Projector.from_kwargs(
            in_features=hidden_size,
            out_features=hidden_size,
            **projector_kwargs
        )

    def forward(self, time_step: Tensor):
        """
        Compute temporal embedding for input timesteps.

        Args:
            time_step: Time tensor, typically shape `(B,)`.

        Returns:
            Tensor of shape `(B, hidden_size)`.
        """
        if self.t_max is not None:
            # Align bounded time range to the default sinusoidal scale before embedding.
            time_step = time_step * (self.max_period / self.t_max)

        emb = timestep_embedding(
            timesteps=time_step,
            dim=self.hidden_size,
            max_period=self.max_period,
        )
        emb = self.projector.forward(emb)
        # (batch_size, num_features)
        return emb
# EOF
