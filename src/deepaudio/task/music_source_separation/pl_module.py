from collections import defaultdict

import torch
from torch import Tensor

from deepaudio.lightning import LightningModuleAdapter
from deepaudio.utils.helper import AudioHelper
from deepaudio.loss.task.music_source_separation import MSSLoss, Preset as MSSPreset
from deepaudio.evaluator.separator import SeparatorEvaluator
from deepaudio.plotter import MOEPlotter

from deepaudio.protocol.model import Separator
from deepaudio.protocol.loss import MultipleLoss


class MusicSourceSeparation(LightningModuleAdapter):
    model: Separator
    loss_fn: MultipleLoss
    def __init__(
        self,
        loss_preset: MSSPreset = MSSPreset.L1_WAV_L1_COMPRESSED_SP,
        model_or_dict: Separator = None,
        **lightning_module_kwargs
    ):
        super().__init__(model=model_or_dict, **lightning_module_kwargs)

        self.audio_helper = AudioHelper()
        self.loss_fn = MSSLoss.from_preset(loss_preset)
        self.evaluator = SeparatorEvaluator(verbose=False)
        self._val_metric_accumulator = defaultdict(list)

    @property
    def example_input_array(self):
        return self.audio_helper.example_input_array

    def training_step(self, batch, _):
        mixture, target_named_waveforms = batch
        predicted_named_waveforms = self.model.forward(mixture)
        total_loss = self._zero_loss()

        for source_name, predicted_waveform in predicted_named_waveforms.items():
            loss, loss_dict = self.loss_fn.forward(
                predicted_waveform,
                target_named_waveforms[source_name],
            )
            total_loss += loss
            self.log_dict(loss_dict, prefix=f"train/{source_name}/loss")

        self.log("train/loss", total_loss, prog_bar=True)
        return total_loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_model()

    def plot_model(self):
        moe_plotter = MOEPlotter.from_module(self.model)
        expert_figs = moe_plotter.plot_experts()
        self.log_figures("Expert", expert_figs)
        adt_figs = moe_plotter.plot_adt()
        self.log_figures("ADT", adt_figs)

    def validation_step(self, batch, _):
        mixture, target_named_waveforms = batch
        predicted_named_waveforms = self.model.forward(mixture)
        total_loss = self._zero_loss()

        for source_name, predicted_waveform in predicted_named_waveforms.items():
            target_waveform = target_named_waveforms[source_name]
            loss, loss_dict = self.loss_fn.forward(predicted_waveform, target_waveform)
            metric_dict = self.evaluator.forward(predicted_waveform, target_waveform)
            total_loss += loss

            self._accumulate_validation_metrics(loss_dict, prefix=f"val/{source_name}/loss")
            self._accumulate_validation_metrics(metric_dict, prefix=f"val/{source_name}/metric")

        self._val_metric_accumulator["val/loss"].append(total_loss.detach())
        return total_loss

    def on_validation_epoch_end(self):
        if not self._val_metric_accumulator:
            return

        epoch_metrics = {
            name: torch.stack(values).mean()
            for name, values in self._val_metric_accumulator.items()
        }
        self.log_dict(epoch_metrics, prog_bar=False, sync_dist=True)
        self._val_metric_accumulator.clear()

    def _accumulate_validation_metrics(self, metrics: dict[str, Tensor], prefix: str):
        for name, value in metrics.items():
            if hasattr(value, "detach"):
                value = value.detach()
            self._val_metric_accumulator[f"{prefix}/{name}"].append(value)

    def _zero_loss(self) -> Tensor:
        return torch.tensor(0.0, device=self.device)
# EOF
