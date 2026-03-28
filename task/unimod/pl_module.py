import math
from typing import Literal, Optional, List, Dict
from dataclasses import asdict

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange, repeat
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.module.projector import Projector, ExpertType
from deepaudio.module.hyper_connection import plot_connection_matrix
from deepaudio.utils.helper import AudioHelper

from deepaudio.model.protocol import Codec, CodecEncodeOutput, GridFormer

BEG = "<BEG>"
EOS = "<EOS>"
CLS = "<CLS>"
REG = "<REG>"

_LAMBDA = 0.01


class UniMod(LightningModuleAdapter):
    model: GridFormer
    def __init__(
        self,
        codec_or_dict: Codec,
        codec_checkpoint_path: Optional[str] = None,
        language_model_type: Literal["bert", "clap"] = "bert",
        use_codec_z: bool = False,
        weight_reg: float = 0.01,
        reg_target: Literal["z", "codes"] = "z",
        subdir="UniMod",
        **kwargs
    ):
        super().__init__(subdir=subdir, **kwargs)
        self.save_hyperparameters(ignore=["codec_or_dict"] + list(kwargs.keys()))

        self.codec: Codec = self.create_model(codec_or_dict, codec_checkpoint_path)
        if hasattr(self.codec, "config"):
            codec_or_dict = asdict(self.codec.config)
            self.hparams.update({"codec": codec_or_dict})
        else:
            codec_or_dict = None

        self.language_model_type = language_model_type
        self.language_model, self.parse_instruction = self.load_language_model(language_model_type)

        self.output_heads = nn.ModuleDict({
            CLS: Projector.from_kwargs(
                in_features=self.model.hidden_size,
                out_features=self.codec.num_codebooks * self.codec.codebook_dim * self.codec.codebook_size,
                expert_type=ExpertType.LINEAR,
            ),
            REG: Projector.from_kwargs(
                in_features=self.model.hidden_size,
                out_features=self.codec.hidden_size if reg_target == "z" else self.codec.num_codebooks * self.codec.codebook_dim,
                expert_type=ExpertType.FFN,
            ),
        })

        self.helper = AudioHelper()

        self._freeze_modules()
        self._enforce_frozen_modules_eval()

        self.use_codec_z = use_codec_z
        self.weight_reg = weight_reg
        self.reg_target = reg_target

    def _freeze_modules(self):
        self.freeze_model(self.codec)
        self.freeze_model(self.language_model)
        self.freeze_model(self.helper)

    def _enforce_frozen_modules_eval(self) -> None:
        self.codec.eval()
        self.language_model.eval()
        self.helper.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._enforce_frozen_modules_eval()
        return self

    def on_train_start(self):
        super().on_train_start()
        self._enforce_frozen_modules_eval()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._enforce_frozen_modules_eval()

    @property
    def muon_and_other_parameters(self):
        moun_params, other_params = self.model.muon_and_other_parameters
        other_params += list(self.output_heads.parameters())
        return moun_params, other_params

    def training_step(self, batch, *_):
        orig_waveform, natural_instruction, target_waveform = batch

        with torch.no_grad():
            input_codec_output = self.codec.encode(orig_waveform) # (b t d)
            prompt = self.parse_instruction(natural_instruction) # (b l d)
            target_codec_output = self.codec.encode(target_waveform)

        indices = input_codec_output.indices # (b t k)
        grid_indices = self.codec.quantizer.indices_to_levels(indices) # (b t g1 g2)
        grid_indices = grid_indices.flatten(-2) # b t g

        if self.use_codec_z:
            hidden_state = input_codec_output.z
        else:
            hidden_state = None

        hidden_state = self.model.forward(
            grid_indices=grid_indices,
            prompt=prompt,
            hidden_state=hidden_state,
        ) # (b t g c)

        loss_cls, logits, acc = self._compute_classification_loss(hidden_state, target_codec_output)

        self.log("loss/classification", loss_cls, prog_bar=True)
        self.log("acc", acc, prog_bar=True)

        loss_reg, z = self._compute_regression_loss(hidden_state, target_codec_output)
        self.log("loss/regression", loss_reg, prog_bar=True)

        loss = loss_cls + loss_reg * self.weight_reg
        self.log(f"loss/total_lambda={self.weight_reg}", loss, prog_bar=True)

        return {
            "loss": loss,
            "logits": logits,
            "z": z,
            "target_codec_output": target_codec_output,
            "orig_waveform": orig_waveform,
            "natural_insturction": natural_instruction,
            "target_waveform": target_waveform,
        }

    def _compute_classification_loss(
        self,
        hidden_state: Tensor,
        target_codec_output: CodecEncodeOutput
    ):
        soft_probs = self.codec.indices_to_probs(target_codec_output.indices, tau=0.5) # b t g1 g2 c
        logits: Tensor = self.output_heads[CLS].forward(hidden_state) # b t C
        logits = rearrange(
            logits,
            "b t (g1 g2 c) -> b t g1 g2 c",
            g1=self.codec.num_codebooks, g2=self.codec.codebook_dim
        )

        mask = self.codec.logits_to_mask(logits)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)

        log_probs = torch.log_softmax(logits, dim=-1)
        loss = -(soft_probs * log_probs).sum(dim=-1).mean()

        target_levels = self.codec.quantizer.indices_to_levels(target_codec_output.indices)
        pred_levels = torch.argmax(logits, dim=-1)
        acc = (pred_levels == target_levels).float().mean()
        return loss, logits, acc

    def _compute_regression_loss(
        self,
        hidden_state: Tensor,
        target_codec_output: CodecEncodeOutput
    ):
        z = self.output_heads[REG].forward(hidden_state)
        if self.reg_target == "codes":
            target = target_codec_output.codes.flatten(start_dim=-2)
        else:
            target = target_codec_output.z
        loss = F.mse_loss(z, target)
        return loss, z

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(
        self,
        outputs,
        num_shows: int = 1,
    ):
        orig = outputs["orig_waveform"][:num_shows]
        natural_insturction = outputs["natural_insturction"][:num_shows]
        target = outputs["target_waveform"][:num_shows]

        logits = outputs["logits"][:num_shows]
        indices = torch.argmax(logits, dim=-1)
        codes = self.codec.indices_to_codes(indices)
        z = self.codec.project_codes(codes).float()
        pred_by_logits = self.codec.decode(z)

        z = outputs["z"][:num_shows]
        if self.reg_target == "codes":
            z = rearrange(z, "b t (k d) -> b t k d", k=self.codec.num_codebooks, d=self.codec.codebook_dim)
            z = self.codec.latents_to_codes(z)
            z = self.codec.project_codes(z)
        pred_by_z = self.codec.decode(z)

        rec = self.codec.decode(outputs["target_codec_output"].z[:num_shows].float())
        figs = self.helper.plot_audios([orig, target, pred_by_logits, pred_by_z, rec])

        for i, fig in enumerate(figs):
            fig.suptitle(
                f"{natural_insturction[i]}",
                fontweight="bold",
                fontsize=20,
                y=0.99,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.99])

        self.log_figures("rollout", figs)

        if hasattr(self.model, "hyper_connections") and self.model.hyper_connections is not None:
            fig = plot_connection_matrix(*self.model.hyper_connections)
            self.log_figure("hyper_connection", fig)
        return figs

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_outputs(outputs)
# EOF
