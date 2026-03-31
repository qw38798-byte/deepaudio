from typing import TYPE_CHECKING

from torch import Tensor

from deepaudio.utils.io import IOHandler
from deepaudio.evaluator.separator import SeparatorEvaluator

if TYPE_CHECKING:
    from deepaudio.protocol.model import Separator

from ..utils.ola import overlap_add
from ..abc import WrapperABC


class SeparatorWrapper(WrapperABC):
    def __init__(
        self,
        model: Separator,
    ):
        """
        Args:
            model (Codec): The codec model to be wrapped.
            mono (bool, optional): If the input audio is mono or not. Defaults to False.
            sample_rate (int, optional): The sample rate of the input audio. Defaults to 44100.
        """
        super().__init__()

        self.model = model
        self.freeze()

        self.io_handler = IOHandler()
        self.evaluator = SeparatorEvaluator(verbose=False)

    def forward(self, waveform: Tensor) -> dict[str, Tensor]:
        assert waveform.ndim == 2
        dim = 1 if self.mono else 0
        x = waveform.unsqueeze(dim)
        named_waveforms = self.model.forward(x)
        named_waveforms = {
            k: v.squeeze(dim)
            for k, v in named_waveforms.items()
        }
        return named_waveforms

    def separate(
        self,
        mixture: Tensor,
        window_size: int = -1,
        step: int = None,
        use_vmap: bool = False,
        verbose: bool = False,
        **vmap_kwds,
    ):
        return overlap_add(
            mixture,
            window_size,
            step=step,
            use_vmap=use_vmap,
            verbose=verbose,
            func=self.forward,
            **vmap_kwds
        )
