import math
from typing import Literal, Optional, List, Dict
from dataclasses import asdict

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from einops import rearrange, repeat
from lightning.pytorch.utilities import rank_zero_only
from fla.models.utils import Cache

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.model.editformer import EditFormer
from deepaudio.module.projector import Projector
from deepaudio.utils.helper import AudioHelper

from .protocol import Codec, EncodeOutput

BEG = "<BEG>"
EOS = "<EOS>"


class EditFormerLightningModule(LightningModuleAdapter):
    model: EditFormer
    def __init__(
        self,
        codec_or_dict: Codec,
        codec_checkpoint_path: Optional[str] = None,
        language_model_type: Literal["bert", "clap"] = "bert",
        sampling_probability: float | None = None,
        e_loss_weight: float = 0.1,
        rollout_chunk_size: int = 8,
        rollout_num_chunks: int = 1,
        rollout_loss_weight: float = 0.2,
        subdir="editformer",
        **kwargs
    ):
        super().__init__(subdir=subdir, **kwargs)
        self.save_hyperparameters(ignore=["codec_or_dict"] + list(kwargs.keys()))

        self.codec: Codec = self.create_model(codec_or_dict, codec_checkpoint_path, max_depth=1)
        self.freeze_model(self.codec)
        if hasattr(self.codec, "config"):
            codec_or_dict = asdict(self.codec.config)
            self.hparams.update({"codec": codec_or_dict})
        else:
            codec_or_dict = None

        self.language_model_type = language_model_type
        self.language_model, self.parse_instruction = self.load_language_model(language_model_type)
        self.freeze_model(self.language_model)
        self.sampling_probability = sampling_probability
        self.e_loss_weight = e_loss_weight
        self.rollout_chunk_size = rollout_chunk_size
        self.rollout_num_chunks = rollout_num_chunks
        self.rollout_loss_weight = rollout_loss_weight

        self.named_embeddings: Dict[str, Tensor] = nn.ParameterDict({
            BEG: nn.Parameter(torch.randn(self.codec.hidden_size) / math.sqrt(self.codec.hidden_size)),
            EOS: nn.Parameter(torch.randn(self.codec.hidden_size) / math.sqrt(self.codec.hidden_size)),
        })

        output_features = self.codec.num_codebooks * self.codec.codebook_size

        self.output_heads = nn.ModuleDict({
            AR: Projector.from_kwargs(
                in_features=self.codec.hidden_size,
                out_features=output_features,
            )
        })
        self.e_head = Projector.from_kwargs(
            in_features=self.codec.hidden_size,
            out_features=self.codec.hidden_size,
        )

        if len(phases) != 1 or phases[0] != AR:
            raise ValueError("Only autoregressive phase is supported in this training setup.")
        self.phase: Literal["supervised", "autoregressive"] = AR

        self.helper = AudioHelper()
        self.freeze_model(self.helper)

    @property
    def muon_parameters(self):
        return self.model.muon_parameters

    @property
    def adamw_parameters(self):
        return self.model.adamw_parameters \
            + list(self.output_heads.parameters()) \
            + list(self.e_head.parameters()) \
            + list(self.named_embeddings.parameters())

    def training_step(self, batch, *_):
        if self.phase != AR:
            raise NotImplementedError(f"Unknown phase {self.phase}")
        return self.autogressive_step(batch)

    def supervised_step(self, batch, *_):
        orig_waveform, natural_instruction, target_waveform = batch
        input_codec_output = self.codec.encode(orig_waveform) # (b t d)
        instruction = self.parse_instruction(natural_instruction) # (b l d)

        eos = self.named_embeddings[EOS][None, None]
        hidden_state = torch.cat([input_codec_output.z, eos], dim=1)
        hidden_state = self.model.encoder.forward(hidden_state, instruction)
        hidden_state = hidden_state[:, :-1] # drop EOS
        target_codec_output = self.codec.encode(target_waveform)
        loss, logits = self._compute_supervised_loss(hidden_state, target_codec_output)

        self.log("loss", loss, prog_bar=True)

        return {
            "loss": loss,
            "logits": logits,
            "target_codec_output": target_codec_output,
            "orig_waveform": orig_waveform,
            "natural_insturction": natural_instruction,
            "target_waveform": target_waveform,
        }

    def _compute_supervised_loss(self, hidden_state: Tensor, target_codec_output: EncodeOutput):
        soft_probs = self.codec.indices_to_probs(target_codec_output.indices, tau=0.5)
        logits: Tensor = self.output_heads[self.phase].forward(hidden_state)
        logits = logits.view_as(soft_probs)

        mask = self.codec.logits_to_mask(logits)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, -1e9)

        log_probs = torch.log_softmax(logits, dim=-1)
        loss = -(soft_probs * log_probs).sum(dim=-1).mean()
        return loss, logits

    def _compute_chunk_rollout_loss(
        self,
        memory: Tensor,
        beg: Tensor,
        target_codec_output: EncodeOutput,
    ) -> Tensor:
        target_z = target_codec_output.z
        target_indices = target_codec_output.indices
        _, time_steps, _ = target_z.shape

        if self.rollout_loss_weight <= 0 or self.rollout_chunk_size <= 0 or time_steps <= 1:
            return torch.zeros((), device=target_z.device, dtype=target_z.dtype)

        chunk_size = min(self.rollout_chunk_size, time_steps)
        num_chunks = max(1, self.rollout_num_chunks)
        max_start = max(0, time_steps - chunk_size)

        if max_start == 0:
            starts = torch.zeros(num_chunks, dtype=torch.long, device=target_z.device)
        else:
            starts = torch.randint(0, max_start + 1, (num_chunks,), device=target_z.device)

        memory_chunks = repeat(memory, "b t d -> (b c) t d", c=num_chunks)

        z_chunks = []
        idx_chunks = []
        prev_inputs = []
        for s in starts.tolist():
            z_chunks.append(target_z[:, s:s+chunk_size])
            idx_chunks.append(target_indices[:, s:s+chunk_size])
            if s == 0:
                prev_inputs.append(beg)
            else:
                prev_inputs.append(target_z[:, s-1:s])

        z_chunks = torch.cat(z_chunks, dim=0)
        idx_chunks = torch.cat(idx_chunks, dim=0)
        prev_input = torch.cat(prev_inputs, dim=0)

        cache = Cache()
        loss_ar = torch.zeros((), device=target_z.device, dtype=target_z.dtype)
        batch_chunks = z_chunks.size(0)

        for t in range(chunk_size):
            hidden_state = self.model.decoder.forward(
                prev_input,
                memory_chunks,
                past_key_values=cache,
            )
            logits = self.output_heads[self.phase].forward(hidden_state)
            logits = rearrange(logits, "b t (k c) -> b t k c", k=self.codec.num_codebooks)

            target_indices_t = idx_chunks[:, t:t+1]
            soft_probs_t = self.codec.indices_to_probs(target_indices_t, tau=0.5)
            if logits.shape != soft_probs_t.shape:
                logits = logits.view_as(soft_probs_t)

            mask = self.codec.logits_to_mask(logits)
            if mask is not None:
                logits = logits.masked_fill(mask == 0, -1e9)

            log_probs = torch.log_softmax(logits, dim=-1)
            loss_ar = loss_ar + (-(soft_probs_t * log_probs).sum(dim=-1).mean())

            if t < (chunk_size - 1):
                pred_indices_t = torch.argmax(logits, dim=-1)
                pred_codes_t = self.codec.indices_to_codes(pred_indices_t)
                pred_z_t = self.codec.project_codes(pred_codes_t).detach()
                gt_z_t = z_chunks[:, t:t+1]

                if self.sampling_probability <= 0:
                    prev_input = gt_z_t
                elif self.sampling_probability >= 1:
                    prev_input = pred_z_t
                else:
                    use_model = (
                        torch.rand(batch_chunks, 1, 1, device=pred_z_t.device)
                        < self.sampling_probability
                    )
                    prev_input = torch.where(use_model, pred_z_t, gt_z_t)

        return loss_ar / chunk_size

    @rank_zero_only
    @torch.no_grad()
    def plot_supervised_outputs(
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
        pred = self.codec.decode(z)

        rec = self.codec.decode(outputs["target_codec_output"].z[:num_shows].float())
        figs = self.helper.plot_audios([orig, target, pred, rec])

        for i, fig in enumerate(figs):
            fig.suptitle(
                f"{natural_insturction[i]}",
                fontweight="bold",
                fontsize=20,
                y=0.99,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.99])

        self.log_figures("EditFormer", figs)
        return figs

    def autogressive_step(self, batch, *_):
        orig_waveform, natural_insturction, target_waveform = batch
        input_codec_output = self.codec.encode(orig_waveform) # (b t d)
        instruction = self.parse_instruction(natural_insturction) # (b l d)
        batch_size = instruction.size(0)

        beg = self.named_embeddings[BEG][None, None].expand(batch_size, -1, -1)
        eos = self.named_embeddings[EOS][None, None].expand(batch_size, -1, -1)

        encoder_input = torch.cat([input_codec_output.z, eos], dim=1)
        target_codec_output = self.codec.encode(target_waveform)
        memory = self.model.encoder.forward(encoder_input, instruction)
        target_z = target_codec_output.z
        decoder_input = torch.cat([beg, target_z], dim=1)
        hidden_state = self.model.decoder.forward(decoder_input, memory)
        hidden_state = hidden_state[:, :-1]

        loss_ce, logits = self._compute_supervised_loss(hidden_state, target_codec_output)
        pred_e = self.e_head.forward(hidden_state)
        loss_e = F.mse_loss(pred_e, target_z)
        loss_ar = self._compute_chunk_rollout_loss(memory, beg, target_codec_output)

        loss = loss_ce + self.e_loss_weight * loss_e + self.rollout_loss_weight * loss_ar

        self.log("loss", loss, prog_bar=True)
        self.log("loss_ce", loss_ce, prog_bar=True)
        self.log("loss_e", loss_e, prog_bar=True)
        self.log("loss_ar", loss_ar, prog_bar=True)
        self.log("sampling_probability", float(self.sampling_probability), prog_bar=False)
        self.log("rollout_chunk_size", float(self.rollout_chunk_size), prog_bar=False)
        self.log("rollout_num_chunks", float(self.rollout_num_chunks), prog_bar=False)
        self.log("rollout_loss_weight", float(self.rollout_loss_weight), prog_bar=False)

        return {
            "loss": loss,
            "loss_ce": loss_ce,
            "loss_e": loss_e,
            "loss_ar": loss_ar,
            "logits": logits,
            "memory": memory,
            "target_codec_output": target_codec_output,
            "orig_waveform": orig_waveform,
            "natural_insturction": natural_insturction,
            "target_waveform": target_waveform,
        }

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_supervised_outputs(outputs)

    def load_language_model(self, language_model_type):
        match language_model_type:
            case "bert":
                from modelscope import BertTokenizer, BertModel
                tokenizer = BertTokenizer.from_pretrained('google-bert/bert-base-uncased')
                model = BertModel.from_pretrained("google-bert/bert-base-uncased")
                def parse_instruction(text) -> Tensor:
                    encoded_input = tokenizer(
                        text,
                        padding="max_length",
                        truncation=True,
                        max_length=64,
                        return_tensors='pt',
                    )
                    encoded_input = self.move_batch(encoded_input)
                    output = model(**encoded_input)
                    return output.last_hidden_state
                return model, parse_instruction
            case _:
                raise NotImplementedError

    @torch.inference_mode()
    def inference(
        self,
        waveform: Tensor,
        instruction: str,
        *,
        teacher_forcing_targets: Tensor | None = None,
    ):
        assert not self.training
        input_codec_output = self.codec.encode(waveform) # (b t d)
        instruction: Tensor = self.parse_instruction(instruction) # (b l d)
        batch_size, time_steps = input_codec_output.z.shape[:2]

        eos = self.named_embeddings[EOS][None, None].expand(batch_size, -1, -1)
        hidden_state = torch.cat([input_codec_output.z, eos], dim=1)
        hidden_state = self.model.encoder.forward(hidden_state, instruction)

        if self.phase == "supervised":
            logits: Tensor = self.output_heads[self.phase].forward(hidden_state)
            logits = logits[:, :-1] # drop EOS
            logits = rearrange(logits, "b t (k c) -> b t k c", k=self.codec.num_codebooks)
            indices = torch.argmax(logits, dim=-1)
            codes = self.codec.indices_to_codes(indices)
            z = self.codec.project_codes(codes).float()
            pred = self.codec.decode(z)
            return pred, logits
        elif self.phase == "autoregressive":
            memory = hidden_state

            decoder_input = self.named_embeddings[BEG][None, None].expand(batch_size, -1, -1)
            cache = Cache()
            logits_list = []

            if teacher_forcing_targets is not None:
                if teacher_forcing_targets.ndim != 3:
                    raise ValueError("`teacher_forcing_targets` must have shape (b, t, d)")
                if teacher_forcing_targets.size(0) != batch_size:
                    raise ValueError("`teacher_forcing_targets` batch size mismatch")
                if teacher_forcing_targets.size(1) < time_steps:
                    raise ValueError("`teacher_forcing_targets` time dimension is shorter than input sequence")

            for i in range(time_steps):
                hidden_state = self.model.decoder.forward(
                    decoder_input[:, i:i+1],
                    memory,
                    past_key_values=cache
                )
                logits = self.output_heads[self.phase].forward(hidden_state)
                logits_list.append(logits)

                if teacher_forcing_targets is not None:
                    z = teacher_forcing_targets[:, i:i+1]
                else:
                    logits = rearrange(logits, "b t (k c) -> b t k c", k=self.codec.num_codebooks)
                    indices = torch.argmax(logits, dim=-1) # b t k
                    codes = self.codec.indices_to_codes(indices)
                    z = self.codec.project_codes(codes)
                decoder_input = torch.cat([decoder_input, z], dim=1)

            z = decoder_input[:, 1:]
            pred = self.codec.decode(z)
            return pred, torch.cat(logits_list, dim=1)
        raise NotImplementedError(f"Unknown phase {self.phase}")
# EOF
