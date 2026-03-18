from typing import Protocol, Dict
from pathlib import Path

from torch import Tensor

from deepaudio.protocol.model.codec import Codec, VQEncodeOutput
from deepaudio.evaluator.codec import CodecEvaluator
from deepaudio.utils.io import IOHandler


class CodecWrapper(Protocol):
    model: Codec
    mono: bool
    sample_rate: int
    evaluator: CodecEvaluator
    io_handler: IOHandler
    save_ext: str
    device: str

    def encode(self, x: Tensor) -> VQEncodeOutput:
        ...

    def decode(self, z: Tensor):
        ...

    def forward(self, waveform: Tensor) -> Tensor:
        """
        Resconstruct the input waveform by `self.decode(self.encode(x))`

        Args:
            waveform (Tensor): (num_channels, num_frames)

        Returns:
            Tensor: reconstructed waveform
        """
        ...

    def reconstruct(
        self,
        waveform: Tensor,
        window_size: int = -1,
        step: int = None,
        use_vmap: bool = False,
        verbose: bool = False,
        **vmap_kwds,
    ):
        ...

    def save_waveforms(
        self,
        named_waveforms: Dict[str, Tensor],
        save_dir: Path,
        sample_rate: int,
    ):
        ...
# EOF