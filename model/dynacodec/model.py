from typing import Optional

from torch import nn
from einops import rearrange

from deepaudio.protocol.model.codec import Codec

from .module import Encoder, Quantizer, Decoder, Config
from ..utils import ModelRegistry
from ..types import ModelName


@ModelRegistry.register(ModelName.DYNACODEC)
class DynaCodec(nn.Module, Codec):
    def __init__(self, config: Optional[Config] = None):
        super().__init__()
        if config is None:
            config = Config()
        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)
        self.quantizer = Quantizer(config)

    def encode(self, x):
        z = self.encoder(x)
        z = rearrange(z, "b c t -> b t c")
        return self.quantizer.forward(z)

    def decode(self, z):
        z = rearrange(z, "b t c -> b c t")
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x).z)

    def latents_to_codes(self, x):
        return self.quantizer.latents_to_codes(x)

    def project_codes(self, codes):
        return self.quantizer.project_codes(codes)

    def snap_codes(self, codes):
        return self.quantizer.snap_codes(codes)

    def indices_to_codes(self, indices):
        return self.quantizer.indices_to_codes(indices)

    def codes_to_indices(self, codes):
        return self.quantizer.codes_to_indices(codes)

    def indices_to_probs(self, indices, tau: float = 0.1):
        return self.quantizer.indices_to_probs(indices, tau=tau)

    def logits_to_mask(self, logits):
        return self.quantizer.logits_to_mask(logits)

    @property
    def level_list(self):
        return self.quantizer.level_list

    @property
    def num_codebooks(self):
        return self.quantizer.num_codebooks

    @property
    def num_channels(self):
        return self.config.in_channels

    @property
    def sample_rate(self):
        return self.config.sample_rate

    @property
    def hidden_size(self):
        return self.quantizer.hidden_size

    @property
    def codebook_size(self):
        return self.quantizer.codebook_size

    @property
    def codebook_dim(self):
        return self.quantizer.codebook_dim


DynaCodec.Config = Config
DynaCodec.default_checkpoint_path = f"/mnt/pami201/zhuyin/model/dynacodec/md.ckpt"
# EOF
