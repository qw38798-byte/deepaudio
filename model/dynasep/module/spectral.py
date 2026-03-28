from ..config import BackboneConfig, DecoderConfig, EncoderConfig
from .common import Decoder as _Decoder
from .common import Encoder as _Encoder


class Encoder(_Encoder):
    def __init__(self, config: EncoderConfig, backbone_config: BackboneConfig) -> None:
        super().__init__(config, backbone_config, ndim=2)


class Decoder(_Decoder):
    def __init__(self, config: DecoderConfig, backbone_config: BackboneConfig) -> None:
        super().__init__(config, backbone_config, ndim=2)
