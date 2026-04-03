# Origin: https://github.com/descriptinc/descript-audio-codec
from typing import Dict

import dac
import torch
from torch.utils import data as data
from torch import nn, Tensor
from einops import rearrange

from deepaudio.protocol.model.codec import VQEncodeOutput, Codec
from deepaudio.environ.zoo import DAC_DIR

from .. import ZooName, PretrainedModelRegistry


@PretrainedModelRegistry.register(ZooName.DAC)
class DAC(nn.Module, Codec):
    """
    Original DAC weights, only used for mono audios.

    Profiles:
    =======================================
    ```
    DAC:73.10 M
    └── model.DAC:73.10 M
    │   └── encoder.Encoder:21.27 M
    │   ├── quantizer.ResidualVectorQuantize:234.14 K
    │   ├── decoder.Decoder:51.60 M
    ```

    Eval Results on MUSDB
    =======================================
    Speed: 50 seconds per track on a single NVidia RTX 4090D.

    Total: 40 minutes ~ 50 minutes

    Label: = ["bass", "drums", "other", "vocals"]

    >>> sdrs = dac.eval_musdb(save_dir="assets")
    tensor([17.9614,  8.8322,  8.7723,  9.1994])

    >>> sdrs = dac.eval_musdb(save_dir="assets", snr=10)
    tensor([9.8531, 6.4997, 6.3574, 6.6545])

    Eval Results on Rawstems
    =======================================
    >>> codec.eval_rawstems(save_dir="assets")
    100%|██████████| 1000/1000 [02:51<00:00,  5.82it/s]
    Bass -> Mean SDR: 16.069290161132812, Median SDR: 16.05638313293457
    100%|██████████| 1000/1000 [02:52<00:00,  5.81it/s]
    Rhy -> Mean SDR: 7.104369163513184, Median SDR: 5.965610027313232
    100%|██████████| 1000/1000 [02:52<00:00,  5.81it/s]
    Voc -> Mean SDR: 11.885546684265137, Median SDR: 11.891956329345703
    """

    def __init__(
        self,
        model_path: str,
        sample_rate: int,
    ):
        super().__init__()

        self.model = dac.DAC.load(model_path, weights_only=True)
        self.sample_rate = sample_rate

    @classmethod
    def from_version(cls, version="44khz_8kbps"):
        if version == "44khz_8kbps":
            model_path = f"{DAC_DIR}/weights_{version}_0.0.1.pth"
            return cls(model_path=model_path, sample_rate=44100)
        else:
            raise ValueError(f"Unknown version: {version}")

    def encode(self, waveform: Tensor):
        z, indices, latents, commitment_loss, codebook_loss = self.model.encode(waveform)
        # waveform: (2, 1, 44100)
        # z: (2, 1024, 86)
        # indices: (2, 9, 86)
        # latents: (2, 72, 86)
        n_codebooks = self.model.quantizer.n_codebooks
        latents = rearrange(latents, "b (c d) t -> b t c d", c=n_codebooks)
        codes = self.latents_to_codes(latents)
        return VQEncodeOutput(
            quantized_latents=z.mT, # (b t d): 2, 86, 1024
            indices=indices.mT, # 2, 86, 9
            latents=latents, # 2, 86, 9, 8
            codebook_vectors=codes,
        )

    def decode(self, z: Tensor) -> Tensor:
        return self.model.decoder(z.mT) # (b 1 d)

    def latents_to_codes(self, latents: Tensor):
        latent_list = rearrange(latents, "b t k d -> k b d t")
        codes_list = []

        for i, latents in enumerate(latent_list):
            codes_i, _ = self.model.quantizer.quantizers[i].decode_latents(latents)
            codes_list.append(codes_i)

        codes = torch.stack(codes_list)
        return rearrange(codes, "k b d t -> b t k d")

    def indices_to_codes(self, indices: Tensor, special_ids_map: Dict[int, Tensor] = None):
        # indices: (b t k)
        if special_ids_map is not None:
            special_ids = list(special_ids_map.keys())

            special_masks = []
            for special_id in special_ids:
                special_masks.append(indices == special_id)
            total_specical_mask = sum(special_masks) > 0

            indices = torch.where(total_specical_mask, 0, indices)

        codes_list = []
        for i in range(indices.size(-1)):
            # b t d
            codes = self.model.quantizer.quantizers[i].embed_code(indices[..., i])
            #
            if special_ids_map is not None:
                codes = torch.where(total_specical_mask[..., i:i+1], 0, codes)
                # print(codes.shape)
                for t, special_mask in enumerate(special_masks):
                    # print(torch.where(special_mask[..., i:i+1], special_ids_map[special_ids[t]], 0).shape)
                    codes = codes + torch.where(special_mask[..., i:i+1], special_ids_map[special_ids[t]], 0)

            codes_list.append(codes)
        return torch.stack(codes_list, dim=-2)

    def codes_to_indices(self, codes):
        codes_list = rearrange(codes, "b t k d -> k b d t")
        indices_list = []

        for i, codes in enumerate(codes_list):
            _, indices_i = self.model.quantizer.quantizers[i].decode_latents(codes)
            indices_list.append(indices_i)

        return torch.stack(indices_list, dim=-2)

    def project_codes(self, codes: Tensor): # (b t d)
        codes_list = rearrange(codes, "b t k d -> k b d t")
        z_list = []

        for i, codes in enumerate(codes_list):
            # z_q, indices = self.model.quantizer.quantizers[i].decode_latents(codes.mT)
            z_list.append(self.model.quantizer.quantizers[i].out_proj(codes))

        z = sum(z_list)
        return rearrange(z, "b d t -> b t d")

    def forward(self, x: Tensor):
        assert x.ndim == 3 and x.size(1) == 1
        z = self.encode(x).quantized_latents
        return self.decode(z)

    def indices_to_probs(self, indices, tau = 1):
        return nn.functional.one_hot(indices, num_classes=self.codebook_size)

    @property
    def codebook_size(self):
        return self.model.codebook_size

    @property
    def num_codebooks(self):
        return self.model.n_codebooks

    @property
    def hidden_size(self):
        return self.model.latent_dim

    @property
    def num_channels(self):
        return 1
# EOF