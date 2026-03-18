from typing import Tuple

from torch import Tensor
from deepaudio.model.protocol import Model as _Model


class Model(_Model):
    hidden_size: int
    def forward(self, waveform: Tensor) -> Tuple[Tensor, ...]:
        """
        _summary_

        Args:
            waveform (Tensor): (batch_size, num_channels, time_steps)

        Returns:
            hidden_state: (batch_size, sequence_length, hidden_size)
            other_returns (Optional): Unused returns.
        """
        ...
