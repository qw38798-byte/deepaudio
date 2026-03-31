from ..config import BackboneConfig
from .common import Decoder as _Decoder
from .common import Encoder as _Encoder


class Encoder(_Encoder):
    def __init__(self, config: BackboneConfig) -> None:
        super().__init__(config, ndim=1)


class Decoder(_Decoder):
    def __init__(self, config: BackboneConfig) -> None:
        super().__init__(config, ndim=1)
