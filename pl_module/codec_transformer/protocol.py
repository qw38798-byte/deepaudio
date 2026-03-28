from typing import Protocol, Dict, Literal

from torch import Tensor

from deepaudio.utils.helper import AudioHelper
from deepaudio.model.protocol.codec import Codec, EncodeOutput
from deepaudio.model.protocol import Transformer

from deepaudio.wrapper.tokenizer import CodebookBasedTokenizer


STEP_OUTPUTS = Dict[
    Literal["waveform", "z", "masked_z", "masked_codes", "rec_z", "rec_codes"],
    Tensor
]


class ActType(Protocol):
    tokenizer: CodebookBasedTokenizer
    model: Transformer
    helper: AudioHelper