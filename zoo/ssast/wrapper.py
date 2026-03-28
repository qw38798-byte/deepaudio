from typing import Literal
from pathlib import Path

import torch
from torch import Tensor, nn
from torchaudio.transforms import MelSpectrogram
from einops import rearrange

from deepaudio.environ.zoo import SSAST_PATH

from .model import ASTModel
from .. import ZooName, PretrainedModelRegistry


@PretrainedModelRegistry.register(ZooName.SSAST)
class SSAST(ASTModel):
    def __init__(
        self,
        model_path: str = SSAST_PATH,
        sample_rate: int = 16000,
        **spec_kwargs
    ):
        model_size: Literal["base"] = Path(model_path).stem.split("-")[1].lower()

        match model_size:
            case "base":
                self.patch_kwargs = {
                    "fshape": 16,
                    "tshape": 16,
                    "fstride": 16,
                    "tstride": 16,
                }
            case _:
                raise NotImplementedError

        super().__init__(
            label_dim=1, # meaningless since we only need the feature BEFORE the head
            input_fdim=128, # n_mels
            input_tdim=1024, # Why Transformer needs a given t_dim ?
            model_size=model_size,
            pretrain_stage=False, #
            load_pretrained_mdl_path=model_path,
            **self.patch_kwargs
        )

        # From Paper: https://arxiv.org/pdf/2203.16691
        # Input Processing. Identical to the SSAST, we take as input
        # a 16khz audio waveform and convert it into 128-dimensional
        # log Mel filterbank features with a frame length of 25 ms and
        # frame shift of 10 ms. Like AST and SSAST, we normalize the
        # input to mean 0 and standard deviation 0.5 . This spectrogram is
        # then split when patch-based into a series of 16 filter ×16 frame
        # tokens and when frame-based into 128 filter ×2 frame tokens.
        self.sample_rate = sample_rate
        default_kwargs = {
            "sample_rate": self.sample_rate,
            "n_fft": int(self.sample_rate * 0.025),
            "hop_length": int(self.sample_rate * 0.01)
        }
        self.spec_kwargs = default_kwargs | spec_kwargs
        self.mel_spectrogram = MelSpectrogram(
            n_mels=128,
            **self.spec_kwargs,
        )

    def waveform_to_spectrogram(self, waveform: Tensor):
        spectrogram = self.mel_spectrogram.forward(waveform) # b c f t
        dim = (-2, -1)
        spectrogram = torch.log1p(spectrogram)
        # It has std = 1 instead of 0.5, however, the difference can be learned easily during finetune.
        spectrogram = (spectrogram - spectrogram.mean(dim=dim, keepdim=True)) / (1e-8 + spectrogram.std(dim=dim, keepdim=True))
        return spectrogram

    def forward(
        self,
        waveform: Tensor,
    ):
        assert waveform.ndim == 3
        assert waveform.size(1) == 1, "Original SSAST only supports MONO audios."

        spectrogram = self.waveform_to_spectrogram(waveform) # b c f t
        *_, F, T = spectrogram.shape

        fshape, tshape = self.patch_kwargs["fshape"], self.patch_kwargs["tshape"]
        assert F % fshape == 0, \
            f"Some frequency bins ({F} % {fshape}) are lost."
        n_pad = (- T % tshape) % tshape
        spectrogram = nn.functional.pad(spectrogram, (0, n_pad))

        x = rearrange(spectrogram, "b 1 f t -> b 1 t f")

        B = x.shape[0]
        x = self.v.patch_embed(x)
        if self.cls_token_num == 2:
            cls_tokens = self.v.cls_token.expand(B, -1, -1)
            dist_token = self.v.dist_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, dist_token, x), dim=1)
        else:
            cls_tokens = self.v.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)

        orig_len = x.size(1)
        assert orig_len <= 514
        n_pad = 514 - x.size(1)
        x = nn.functional.pad(x, (0, 0, 0, n_pad))
        x = x + self.v.pos_embed
        x = self.v.pos_drop(x)
        x = x[:, :orig_len-n_pad]

        for blk_id, blk in enumerate(self.v.blocks):
            x = blk(x)
        x = self.v.norm(x)

        x = x[:, self.cls_token_num:, :]
        return x # b t d

    @property
    def hidden_size(self):
        return self.original_embedding_dim
# EOF