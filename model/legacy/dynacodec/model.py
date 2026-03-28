from torch import nn, Tensor
from einops import rearrange

from deepaudio.environ import DEFAULT_PRETRAINED
from deepaudio.model import ModelRegistry, ModelName
from deepaudio.model.protocol import CodecEncodeOutput

from .module import Encoder, Quantizer, Decoder, Config


@ModelRegistry.register(ModelName._DYNACODEC)
class DynaCodec(nn.Module):
    _compiled = False
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.encoder_config)
        self.decoder = Decoder(config.decoder_config)
        self.quantizer = Quantizer(config.quantizer_config)

    def encode(self, x):
        z = self.encoder(x)
        z = rearrange(z, "b c t -> b t c")
        z, indices, codes = self.quantizer.forward(z)
        return CodecEncodeOutput(z=z, indices=indices, codes=codes)

    def decode(self, z):
        z = rearrange(z, "b t c -> b c t")
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x).z)

    def latents_to_codes(self, x):
        return self.quantizer.latents_to_codes(x)

    def project_codes(self, codes):
        return self.quantizer.project_codes(codes)

    def indices_to_codes(self, indices, *args, **kwargs):
        return self.quantizer.indices_to_codes(indices, *args, **kwargs)

    def codes_to_indices(self, codes):
        return self.quantizer.codes_to_indices(codes)

    def smooth_label(self, label: Tensor, label_smoothing: float = 0.1):
        return self.quantizer.smooth_label(label, label_smoothing)

    @property
    def level_list(self):
        return self.quantizer.level_list

    @property
    def num_codebooks(self):
        return self.quantizer.num_codebooks


DynaCodec.Config = Config
DynaCodec.default_checkpoint_path = f"{DEFAULT_PRETRAINED}/dynacodec/v2.ckpt"
# EOF