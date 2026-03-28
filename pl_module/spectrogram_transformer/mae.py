import math
from typing import Optional

import torch
from torch import Tensor, nn
from einops import rearrange
from lightning.pytorch.utilities import rank_zero_only
from matplotlib import pyplot as plt

from deepaudio.module.projector import Projector
from deepaudio.framework.masked_autoencoder import MaskedAutoEncoder, TaskType

from .base import ASTBase


MASK = "mask"


class MAEAST(ASTBase):
    """ MAE-AST: Masked Autoencoding Audio Spectrogram Transformer
    
    Paper: https://arxiv.org/pdf/2203.16691
    """
    masked_autoencoder: MaskedAutoEncoder

    def init_ast(
        self,
        mask_ratio: Optional[float] = 0.7, # 0.5 is inappropriate for DEBUG!!!
        **ast_kwargs
    ):
        super().init_ast(**ast_kwargs)

        assert 0. <= mask_ratio <= 1.
        self.mask_ratio = mask_ratio

        self.masked_autoencoder = MaskedAutoEncoder(
            task_heads={
                TaskType.REG: Projector.from_kwargs(
                    self.hidden_size, self.patch_dim, expert_type="linear",
                ),
                TaskType.INFO_NCE: Projector.from_kwargs(
                    self.hidden_size, self.patch_dim, expert_type="linear",
                ),
            },
            mask_ratio=self.mask_ratio
        )
        self.named_embedding = nn.ParameterDict({
            MASK: nn.Parameter(
                torch.randn(self.hidden_size) / math.sqrt(self.hidden_size)
            )
        })

    @property
    def mask_token_embedding(self) -> Tensor:
        return self.named_embedding[MASK]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            outputs = self.forward(self.example_input_array.to(self.device))
            self.plot_outputs(outputs)

    def training_step(self, batch, *_):
        waveform = batch
        return self.forward(waveform, use_logger=True)

    def forward(self, waveform: Tensor, use_logger: bool = False):
        spectrogram = self.waveform_to_spectrogram(waveform)
        sequence, grid_shape = self.patchifier.forward(spectrogram)

        B, T, C = sequence.shape
        mask = self.masked_autoencoder.create_mask((B, T), device=self.device) # B T
        valid_tokens = sequence[mask] # (N C)
        valid_seq = rearrange(valid_tokens, "(b t) d -> b t d", b=B) # B T' C

        hidden_state = self.linear_projection(valid_seq) # B T' D
        positional_embedding = self.positional_embedding(T)[None].expand(B, -1, -1) # B T D
        valid_positional_embedding = rearrange(positional_embedding[mask], "(b t) d -> b t d", b=B)
        hidden_state = hidden_state + valid_positional_embedding

        assert not self.model.encoder.is_causal
        hidden_state, *_ = self.model.encoder.forward(hidden_state) # B T' D

        full_seq = self.mask_token_embedding[None, None, :].expand(B, T, -1) # B T D
        masked_seq = self.masked_autoencoder.unmask_scatter(hidden_state, mask, full_seq)
        masked_seq = masked_seq + positional_embedding # B T D

        assert not self.model.decoder.is_causal
        hidden_state, *_ = self.model.decoder.forward(masked_seq, masked_seq, masked_seq)

        # Reconstruction
        reconstruction_loss, prediction = self.masked_autoencoder.compute_regression_loss(
            masked_representation=hidden_state[~mask],
            target_embedding=sequence[~mask],
            return_prediction=True
        )

        info_nce_loss = self.masked_autoencoder.compute_info_nce_loss(
            masked_representation=hidden_state[~mask],
            positive_embedding=sequence[~mask],
            negative_embedding=sequence[mask],
        )

        loss = reconstruction_loss + 0.1 * info_nce_loss

        if use_logger:
            self.log("REC", reconstruction_loss, prog_bar=True)
            self.log("InfoNCE", info_nce_loss, prog_bar=True)
            self.log_dict(
                {"MAE/REC": reconstruction_loss,
                 "MAE/InfoNCE": info_nce_loss}
                )

        return {
            "loss": loss,
            "mask": mask,
            "sequence": sequence,
            "prediction": prediction,
            "grid_shape": grid_shape
        }

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(
        self,
        outputs,
        *,
        num_shows: int = 1,
    ):
        sequence = outputs["sequence"] # B T C
        mask = outputs["mask"]
        prediction = outputs["prediction"]
        grid_shape = outputs["grid_shape"]

        assert not prediction.isnan().any()

        prediction = prediction.view(sequence.size(0), -1, self.patch_dim)

        prediction = self.masked_autoencoder.unmask_scatter(
            prediction,
            mask=~mask,
            target_sequence=torch.ones_like(sequence) * sequence.min(),
        )

        num_shows = min(sequence.size(0), num_shows)

        rollout_fig_list = []
        input_fig_list = []
        masked_fig_list = []
        predict_fig_list = []

        for i in range(num_shows):
            rollout_fig, roll_outaxes = plt.subplots(1, 3)
            input_fig, input_ax = plt.subplots()
            masked_fig, masked_ax = plt.subplots()
            predict_fig, predict_ax = plt.subplots()

            seq = sequence[i]
            pred = prediction[i]

            self.masked_autoencoder.plot_grid(
                seq.view(*grid_shape, -1, *self.patch_shape),
                ax=(roll_outaxes[0], input_ax)
            )

            self.masked_autoencoder.plot_grid(
                seq.view(*grid_shape, -1, *self.patch_shape),
                mask=mask[i].view(*grid_shape),
                ax=(roll_outaxes[1], masked_ax)
            )

            self.masked_autoencoder.plot_grid(
                pred.view(*grid_shape, -1, *self.patch_shape),
                mask=~mask[i].view(*grid_shape),
                ax=(roll_outaxes[2], predict_ax)
            )

            rollout_fig_list.append(rollout_fig)
            input_fig_list.append(input_fig)
            masked_fig_list.append(masked_fig)
            predict_fig_list.append(predict_fig)

            self.log_figures("AST/MAE", rollout_fig_list)
            self.log_figures("AST/MAE_input", input_fig_list)
            self.log_figures("AST/MAE_masked", masked_fig_list)
            self.log_figures("AST/MAE_predict", predict_fig_list)
# EOF