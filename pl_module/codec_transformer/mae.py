import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn
from einops import rearrange
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.model import load_weights
from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.framework.masked_autoencoder import MaskedAutoEncoder, TaskType
from deepaudio.wrapper.tokenizer import CodebookBasedTokenizer
from deepaudio.module.projector import Projector, ExpertType

from deepaudio.utils.helper import AudioHelper

from .protocol import Codec, Transformer, STEP_OUTPUTS


BEGIN = "<BEG>"
END = "<END>"
MASK = "<MASK>"


class ActType(LightningModuleAdapter):
    """ Hierarchical Auto-Regressive Prediction for Codec Pre-training
    """
    model: Transformer
    def __init__(
        self,
        codec: Codec,
        codec_checkpoint_path: Optional[str] = None,
        mask_ratio: float = 0.75,
        duration: float = 4.,
        subdir: str = "codec_transformer/mae",
        use_info_nce: bool = True,
        **kwargs
    ):
        super().__init__(subdir=subdir, **kwargs)

        self.helper = AudioHelper(duration=duration)

        if codec_checkpoint_path is not None:
            load_weights(codec, codec_checkpoint_path)

        self.tokenizer = CodebookBasedTokenizer(codec)

        embedding_dim = self.tokenizer.num_codebooks * self.tokenizer.codebook_dim + self.tokenizer.hidden_size

        self.named_embedding: Dict[str, Tensor] = nn.ParameterDict({
            BEGIN: nn.Parameter(torch.randn(embedding_dim) / math.sqrt(embedding_dim)),
            END: nn.Parameter(torch.randn(embedding_dim) / math.sqrt(embedding_dim)),
            MASK: nn.Parameter(torch.randn(embedding_dim) / math.sqrt(embedding_dim)),
        })

        task_heads={
            TaskType.REG: Projector.from_kwargs(
                self.model.hidden_size, embedding_dim, expert_type=ExpertType.LINEAR,
            )
        }

        if use_info_nce:
            task_heads[TaskType.INFO_NCE] = Projector.from_kwargs(
                self.model.hidden_size, embedding_dim, expert_type=ExpertType.LINEAR,
            )

        self.mask_autoencoder = MaskedAutoEncoder(
            task_heads=task_heads,
            mask_ratio=mask_ratio,
        )

    @property
    def example_input_array(self):
        return self.helper.example_input_array

    def _mask_z(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def training_step(self, batch, *_):
        waveform = batch
        return self.forward(waveform, use_logger=True)

    def forward(self, waveform: Tensor, use_logger: bool = False):
        encode_output = self.tokenizer.forward(waveform)

        z = encode_output.z # b t d
        codes = encode_output.codes # b t k c
        codes = rearrange(codes, "b t k c -> b t (k c)")

        q: Tensor = torch.cat([z, codes], dim=-1) # b t d'

        B, T, D = q.shape
        mask = self.mask_autoencoder.create_mask((B, T), device=self.device)
        target_embedding = q[~mask]
        negative_embedding = q[mask]

        q[~mask] = self.named_embedding[MASK].view(1, -1).expand_as(q[~mask])
        masked_z = q[..., :z.size(-1)]
        masked_codes = q[..., z.size(-1):]
        masked_codes = rearrange(masked_codes, "b t (k c) -> b t k c", k=self.tokenizer.num_codebooks)

        begin = self.named_embedding[BEGIN].view(1, 1, -1).expand(B, 1, -1)
        end = self.named_embedding[END].view(1, 1, -1).expand(B, 1, -1)
        hidden_state = torch.cat([begin, q, end], dim=1) # b (t + 2) d'

        assert not self.model.encoder.is_causal
        hidden_state, *_ = self.model.encoder.forward(hidden_state)
        hidden_state = hidden_state[:, 1:-1] # b t d

        loss_dict, results = self.mask_autoencoder.compute_all_losses(
            masked_representation=hidden_state[~mask],
            target_embedding=target_embedding,
            negative_embedding=negative_embedding
        )

        rec_loss = loss_dict[TaskType.REG]
        info_nce_loss = loss_dict.get(TaskType.INFO_NCE, 0)
        loss = rec_loss + info_nce_loss * 0.01

        if use_logger:
            self.log_dict(loss_dict, prefix="MAE-ActType")
            self.log("loss", loss, prog_bar=True)

        prediction = results["prediction"]
        prediction = self.mask_autoencoder.unmask_scatter(prediction, ~mask, q)
        rec_z = prediction[..., :z.size(-1)]
        rec_codes = prediction[..., z.size(-1):]
        rec_codes = rearrange(rec_codes, "b t (k c) -> b t k c", k=self.tokenizer.num_codebooks)

        return {
            "loss": loss,
            "waveform": waveform,
            "z": z,
            "masked_z": masked_z,
            "masked_codes": masked_codes,
            "rec_z": rec_z,
            "rec_codes": rec_codes
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_outputs(outputs)
            outputs = self.forward(self.example_input_array.cuda(), use_logger=False)
            self.plot_outputs(outputs, desc="example")

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(
        self,
        outputs: STEP_OUTPUTS,
        *,
        num_shows: int = 1,
        desc: str = None,
    ):
        waveform = outputs["waveform"][:num_shows]

        z_waveforms = []
        for key in ["masked_z", "rec_z"]:
            z_waveforms.append(self.tokenizer.decode(outputs[key][:num_shows]))

        codes_waveforms = []
        for key in ["masked_codes", "rec_codes"]:
            z_codes = self.tokenizer.project_codes(outputs[key][:num_shows].float())
            codes_waveforms.append(self.tokenizer.decode(z_codes).float())

        raw_figs = self.helper.plot_audios([waveform, self.tokenizer.decode(outputs["z"][:num_shows])])
        z_figs =self.helper.plot_audios(z_waveforms)
        codes_figs = self.helper.plot_audios(codes_waveforms)

        if desc is None:
            desc = ""
        else:
            desc = f"/{desc}"

        self.log_figures(f"ActType/input v.s. rec{desc}", raw_figs)
        self.log_figures(f"ActType/masked v.s. rec z{desc}", z_figs)
        self.log_figures(f"ActType/masked v.s. rec codes{desc}", codes_figs)