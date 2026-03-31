import math
from typing import Optional

from lightning.pytorch import LightningModule

from deepaudio.model.types import ModelName
from deepaudio.protocol.model import Codec, Tokenizer
from deepaudio.model import load_model

from .mixin import CodebookMixin


class CodebookBasedTokenizer(CodebookMixin, LightningModule, Tokenizer):
    def __init__(
        self,
        model: Codec,
        **kwargs,
    ):
        super().__init__()

        self.model = model
        self.freeze()

        required_attrs = [
            "num_channels",
            "hidden_size",
            "num_codebooks",
            "codebook_size",
            "codebook_dim"
        ]

        for attr in required_attrs:
            if hasattr(model, attr):
                value = getattr(model, attr)
            else:
                value = kwargs[attr]
            setattr(self, attr, value)

    @classmethod
    def from_kwargs(
        cls,
        name: ModelName,
        checkpoint_path: Optional[str] = None,
    ):
        match name:
            case ModelName.DYNACODEC:
                ...
            case ModelName._DYNACODEC:
                ...
            case _:
                raise NotImplementedError(f"name={name}")

        model = load_model(name, checkpoint_path=checkpoint_path)
        return cls(model)
# EOF
