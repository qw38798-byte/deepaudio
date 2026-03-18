from typing import List

from torch import Tensor
from matplotlib import pyplot as plt

from deepaudio.utils.plotter import plot_hist

from .protocol import CodecWrapper


class PlotMixin:
    def plot_codes(
        self: CodecWrapper,
        waveform_or_list: Tensor | List[Tensor],
        num_shows: int = 2,
    ):
        if isinstance(waveform_or_list, Tensor):
            waveform_or_list = [waveform_or_list]

        fig, axes = plt.subplots(len(waveform_or_list), num_shows)
        fig.subplots_adjust(wspace=0.5, hspace=0.3)

        for i, waveform in enumerate(waveform_or_list):
            assert waveform.ndim == 2
            waveform = waveform.unsqueeze(0)
            if self.mono:
                waveform = waveform.mean(dim=1, keepdim=True)

            output = self.encode(waveform)
            indices = output.indices # (b t k)

            for j in range(num_shows):
                ax = axes[i, j] if axes.ndim == 2 else axes[j]
                plot_hist(indices[..., j], ax=ax)
                ax.set_ylabel(None)
                # ax.set_yticks([])

        return fig
