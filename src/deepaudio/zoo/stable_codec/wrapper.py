from typing import Literal

from torch import nn, Tensor

from deepaudio.protocol.model.codec import Codec, VQEncodeOutput

from .model import StableCodec as _StableCodec


SupportedVersions = Literal[
    "speech-16k",
]


class StableCodec(nn.Module, Codec):
    """
    Origin: https://github.com/Stability-AI/stable-codec
    """
    num_channels: int = 1
    sample_rate: int = 16_000

    def __init__(self, version: SupportedVersions = "speech-16k"):
        super().__init__()

        self.model = _StableCodec(
            pretrained_model=f"stabilityai/stable-codec-{version}",
        )

    def encode(self, x: Tensor) -> VQEncodeOutput:
        z_q, indices = self.model.encode(x)
        return VQEncodeOutput(
            quantized_latents=z_q.transpose(-1, -2),
            indices=indices.transpose(-1, -2),
        )

    def decode(self, quantized_latents: Tensor) -> Tensor:
        return self.model.model.decode_audio(quantized_latents.transpose(-1, -2))
# EOF