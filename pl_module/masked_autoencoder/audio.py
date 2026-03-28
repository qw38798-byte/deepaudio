import torch
from torch import nn
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.pl_module.utils import AudioBatchProcessor, BatchLayout, factory
from deepaudio.pl_module.utils.mixin import TokenizerMixin, PlotMixin, EvaluatorMixin

from .abc import MAE
from .mixin import RandomMaskMixin


class MaskedAutoEncoderPLM(
    TokenizerMixin,
    RandomMaskMixin,
    PlotMixin,
    EvaluatorMixin,
    MAE
):
    _special_id_maps: nn.ParameterDict
    _output_head: nn.Module
    _valid_ids: nn.Buffer

    _pad_token_id: int
    _mask_token_id: int

    def set_tokenizer(self, tokenizer):
        super().set_tokenizer(tokenizer)

        self._pad_token_id = self.tokenizer.num_classes + 1
        self._mask_token_id = self.tokenizer.num_classes + 2

        self._special_id_maps = nn.ParameterDict({
            str(token_id): nn.Parameter(torch.randn(self.tokenizer.codebook_dim))
            for token_id in [self.pad_token_id, self.mask_token_id]
        })

        self._output_head = self.create_stacked_head(mode="cls")

        self._valid_ids = nn.Buffer(torch.arange(self.tokenizer.num_classes))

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
            return self.tokenizer.indices_to_embedding(indices, self._special_id_maps)
        return fn

    @property
    def output_head(self):
        return self._output_head

    @property
    def mask_token_id(self):
        return self._mask_token_id

    @property
    def pad_token_id(self):
        return self._pad_token_id

    @property
    def valid_ids(self):
        return self._valid_ids

    @property
    def ignore_index(self):
        return self.pad_token_id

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
        input_ids = outputs["input_ids"]
        masked_input_ids = outputs["masked_input_ids"]
        logits = outputs["logits"]

        ground_truth = self.tokenizer.decode(
            self.tokenizer.indices_to_embedding(input_ids, self._special_id_maps)
        )

        x = self.tokenizer.decode(
            self.tokenizer.indices_to_embedding(masked_input_ids, self._special_id_maps)
        )

        y = self.tokenizer.decode(
            self.tokenizer.indices_to_embedding(logits.argmax(dim=-1), self._special_id_maps)
        )

        figs = self.plot_audios(
            [ground_truth, x, y],
            ["Ground Truth", "Input", "Output"],
            max_samples=4,
        )

        for i, fig in enumerate(figs):
            self.log_image(f"masked_autoencoder/{i}", fig)

        metric = self.compute_metric(ground_truth, y)
        self.log_dict(metric, prefix="metric")
# EOF