from typing import Optional

from lightning.pytorch import LightningModule

from deepaudio.model import load_model
from deepaudio.model.types import ModelName
from deepaudio.protocol.model import Codec, Tokenizer

from .mixin import CodebookMixin


class RVQTokenizerWrapper(CodebookMixin, LightningModule, Tokenizer):
    """
    Wrap a Residual Vector Quantizer (RVQ) based codec as a tokenizer.

    The RVQ is a variant of Vector Quantizer (VqType) that quantizes
    the continuous representation z in a residual manner, i.e.,
    z_q = z_q_1 + z_q_2 + ... + z_q_n.
    """
    def __init__(
        self,
        model: Codec,
        num_channels: int,
        num_codebooks: int,
        codebook_size: int,
        codebook_dim: int,
        hidden_size: int,
    ):
        super().__init__()

        self.model = model
        self.freeze()

        self.num_channels = num_channels
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.hidden_size = hidden_size

    @property
    def num_classes(self):
        return self.codebook_size

    @classmethod
    def from_kwargs(
        cls,
        name: ModelName,
        checkpoint_path: Optional[str] = None,
    ):
        model = load_model(name, checkpoint_path=checkpoint_path)

        match name:
            case ModelName._DAC:
                num_channels = 1
                num_codebooks = 9
                codebook_size = 1024
                codebook_dim = 8
                hidden_size = 1024
            case _:
                raise NotImplementedError

        return cls(
            model,
            num_channels=num_channels,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            hidden_size=hidden_size
        )
# EOF
