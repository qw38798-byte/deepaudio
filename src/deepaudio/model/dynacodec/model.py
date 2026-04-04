from typing import Optional

from torch import Tensor, nn
from einops import rearrange

from deepaudio.environ import DYNACODEC_DIR
from deepaudio.protocol.model import Codec, ModelName

from .module import Encoder, Quantizer, Decoder, Config
from ..utils import ModelRegistry
from ..helper import ModelLoader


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

    def encode(self, waveform: Tensor):
        latent_features = self.encoder(waveform)
        latent_features = rearrange(latent_features, "b c t -> b t c")
        return self.quantizer.forward(latent_features)

    def decode(self, quantized_latents: Tensor):
        quantized_latents = rearrange(quantized_latents, "b t c -> b c t")
        return self.decoder(quantized_latents)

    def forward(self, waveform: Tensor):
        return self.decode(self.encode(waveform).quantized_latents)

    def latents_to_codes(self, latents: Tensor):
        return self.quantizer.latents_to_codes(latents)

    def project_codes(self, codes):
        return self.quantizer.project_codes(codes)

    def round_to_codes(self, continuous_codes):
        return self.quantizer.round_to_codes(continuous_codes)

    def indices_to_codes(self, indices):
        return self.quantizer.indices_to_codes(indices)

    def codes_to_indices(self, codes):
        return self.quantizer.codes_to_indices(codes)

    def indices_to_probs(self, indices, tau: float = 0.1):
        return self.quantizer.indices_to_probs(indices, tau=tau)

    def logits_to_mask(self, logits):
        return self.quantizer.logits_to_mask(logits)

    @property
    def num_levels(self):
        return self.quantizer.num_

    @property
    def num(self):
        # Backward-compatible alias. Prefer `num_levels`.
        return self.num_levels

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
        return self.quantizer.input_dim

    @property
    def codebook_size(self):
        return self.quantizer.codebook_size

    @property
    def codebook_dim(self):
        return self.quantizer.codebook_dim

    @classmethod
    def from_version(
        cls,
        version: str = "stereo_24kbps_v1",
    ):
        model = cls(Config())
        checkpoint_path = f"{DYNACODEC_DIR}/{version}.ckpt"
        helper = ModelLoader()
        helper.load(model, checkpoint_path)
        return model
# EOF
