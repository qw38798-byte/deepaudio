import random

import torch
import matplotlib.pyplot as plt
from lightning.pytorch.utilities import rank_zero_only

from deepaudio.pl_module.abc import LightningModuleAdapter
from deepaudio.utils.helper import AudioHelper
from deepaudio.loss import RecLoss

from deepaudio.utils.plotter import plot_moe_monitors, plot_hist

from deepaudio.loss.protocol import MultipleLoss
from deepaudio.protocol.model import Codec


class CodecABC(LightningModuleAdapter):
    model: Codec
    def __init__(
        self,
        *args,
        duration: float = 2.0,
        subdir: str = "Codec",
        criterion: MultipleLoss = None,
        **kwargs
    ):
        super().__init__(*args, subdir=subdir, **kwargs)

        self.helper = AudioHelper(
            num_channels=self.model.num_channels,
            sample_rate=self.model.sample_rate,
            duration=duration,
        )

        if criterion is None:
            criterion = RecLoss.from_preset(name="DynaCodec")

        self.criterion = criterion

    @property
    def example_input_array(self):
        return self.helper.example_input_array

    @rank_zero_only
    @torch.no_grad()
    def plot_outputs(
        self,
        outputs,
        *,
        desc: str = None,
        num_shows: int = 1,
        max_codebook_shows: int = 8
    ):
        real = outputs["real"]
        fake = outputs["fake"]
        indices = outputs["indices"]

        fig_list = self.helper.plot_audios([real, fake], max_samples=num_shows)
        self.log_figures(_concat_desc("rollout", desc), fig_list)

        N = min(indices.size(-1), max_codebook_shows)

        i = random.randint(0, real.size(0) - 1)
        codebook_id = random.randint(0, N - 1)
        fig, ax = plt.subplots()
        plot_hist(indices[i, ..., codebook_id], ax=ax)
        self.log_figure(_concat_desc(f"{codebook_id}-th codebook", desc), fig)

        figs_dict = plot_moe_monitors(self.model)
        for key, figs in figs_dict.items():
            self.log_figures(_concat_desc(key, desc), figs)

def _concat_desc(string, desc):
    if desc is None or desc == "":
        return string
    else:
        return f"{string}/{desc}"
# EOF