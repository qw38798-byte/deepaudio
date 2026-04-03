from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch import nn, Tensor
from torchaudio.functional import resample

from deepaudio.utils.io import IOHandler
from deepaudio.protocol.model import AudioModel
from deepaudio.protocol.dataset import DatasetName, EvalFunc


class WrapperABC(nn.Module, ABC):
    model: AudioModel
    SAVE_EXT: str = "wav"

    _eval_functions: dict[DatasetName, EvalFunc] = {}
    @classmethod
    def register(cls, name: DatasetName):
        def decorator(func: EvalFunc):
            cls._eval_functions[name] = func
            return func
        return decorator

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._eval_functions = {}

    def __init__(self):
        super().__init__()

        self._device_ref = nn.Buffer(torch.empty(0))
        self.io_handler = IOHandler()

    @property
    def device(self):
        return self._device_ref.device

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    @abstractmethod
    def forward(self, *args, **kwargs) -> Tensor | dict[str, Tensor]:
        """
        Make sure the returns is capatible for `utils.overlap_add`
        """
        ...

    def eval_on(
        self,
        dataset: DatasetName,
        *args,
        device: str = "cuda",
        **kwargs
    ):
        self.eval()
        self.to(device)
        return self._eval_functions[dataset](self, *args, **kwargs)

    def save_waveforms(
        self,
        named_waveforms: dict[str, Tensor],
        save_dir: Path,
        sample_rate: int | None = None,
    ):
        if sample_rate is None:
            sample_rate = self.sample_rate

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for name, waveform in named_waveforms.items():
            self.io_handler.save_audio(
                save_dir / f"{name}.{self.SAVE_EXT}",
                _squeeze_waveform(waveform),
                sample_rate
            )

    @property
    def mono(self):
        return self.model.num_channels == 1

    @property
    def sample_rate(self):
        return self.model.sample_rate

    def preprocess_waveform(self, waveform: Tensor, sample_rate: int):
        assert waveform.ndim == 2

        if sample_rate != self.sample_rate:
            waveform = resample(waveform, sample_rate, self.sample_rate)

        if self.mono:
            waveform = waveform.mean(dim=0, keepdim=True)
        else:
            assert waveform.size(0) <= 2, f"Expected mono or stereo input, got {waveform.size(0)} channels"
            if waveform.size(0) == 1:
                waveform = waveform.repeat(2, 1)

        return waveform[None].to(self.device)

    def postprocess_waveform(self, waveform: Tensor): ...


def _squeeze_waveform(waveform: Tensor):
    if waveform.ndim != 2:
        assert waveform.ndim == 3 and waveform.size(0) == 1
        return waveform.squeeze(0)
    else:
        return waveform
# EOF