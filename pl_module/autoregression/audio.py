import torch
from torch import nn
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.pl_module import BasePLM
from deepaudio.pl_module.utils import AudioBatchProcessor, BatchLayout, factory
from deepaudio.pl_module.utils.mixin import TokenizerMixin, EvaluatorMixin, PlotMixin

from .abc import AR


class AutoregressionPLM(
    TokenizerMixin,
    PlotMixin,
    EvaluatorMixin,
    AR,
    BasePLM
):
    _output_head: nn.Module
    def set_tokenizer(self, tokenizer):
        super().set_tokenizer(tokenizer)
        self._output_head = self.create_stacked_head(mode="cls")

    def default_batch_processor(self):
        return AudioBatchProcessor(
            origin_batch_type=BatchLayout.ANONYMOUS,
            target_batch_type=BatchLayout.ANONYMOUS,
        )

    def parse_batch(self, batch):
        batch_dict = self.batch_processor(batch)
        waveform = batch_dict["waveform"]
        _, indices = self.tokenizer.forward(waveform)
        return indices, None

    @property
    def embedding(self):
        def fn(indices):
            return self.tokenizer.indices_to_embedding(indices)
        return fn

    @property
    def output_head(self):
        return self._output_head

    @property
    def ignore_index(self):
        return -100

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.global_step % 1000 == 1:
            self.plot_outputs(outputs)

    def default_optimizer(self, name):
        if name is None:
            name = factory.OptimizerType.ADAMW

        config = factory.OptimizerConfig(
            name=name,
            lr=1e-5,
            weight_decay=1e-5,
        )
        return factory.Optimizer(config)

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(self, outputs):
        target_ids = outputs["target_ids"]
        logits = outputs["logits"]

        ground_truth = self.tokenizer.decode(
            self.tokenizer.indices_to_embedding(target_ids)
        )

        predict = self.tokenizer.decode(
            self.tokenizer.indices_to_embedding(logits.argmax(dim=-1))
        )

        figs = self.plot_audios(
            [ground_truth, predict],
            ["Ground Truth", "Predict"],
            max_samples=4,
        )

        for i, fig in enumerate(figs):
            self.log_image(f"autoregression/{i}", fig)

        metric = self.compute_metric(predict, ground_truth)
        self.log_dict(metric, prefix="metric")
# EOF