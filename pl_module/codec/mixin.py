import random
from typing import Optional

import torch
from torch import Tensor
import matplotlib.pyplot as plt
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.model.protocol import Codec
from deepaudio.loss.protocol import MultipleLoss
from deepaudio.evaluator import CodecEvaluator

from deepaudio.pl_module.utils.mixin import LogMixin, PlotMixin


class CodecMixin(LogMixin, PlotMixin):
    model: Codec
    _evaluator: CodecEvaluator
    _criterion: MultipleLoss

    def init_codec(self, criterion: MultipleLoss):
        self._criterion = criterion
        self._evaluator = CodecEvaluator()

    @property
    def evaluator(self):
        return self._evaluator

    @property
    def criterion(self):
        return self._criterion

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(
        self,
        outputs,
        indices: Optional[Tensor] = None,
        *,
        num_shows: int = 4,
        max_codebook_shows: int = 8
    ):
        real = outputs["real"],
        fake = outputs["fake"],
        indices = outputs["indices"]

        fig_list = self.plot_audios([real, fake], max_samples=num_shows)
        self.log_images(f"audio", fig_list)

        N = min(indices.size(-1), max_codebook_shows)

        i = random.randint(0, real.size(0) - 1)
        codebook_id = random.randint(0, N - 1)
        fig, ax = plt.subplots()
        self.plot_hist(indices[i, ..., codebook_id], ax=ax)
        self.log_image(f"{codebook_id}-th codebook", fig)

        figs_dict = self.plot_moe_monitors(self.model)
        for key, figs in figs_dict.items():
            self.log_images(key, figs)
# EOF