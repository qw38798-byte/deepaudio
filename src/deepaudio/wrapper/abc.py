from abc import ABC, abstractmethod
from pathlib import Path

from torch import Tensor
from lightning.pytorch import LightningModule

from deepaudio.protocol.dataset import DatasetName, EvalFunc


class WrapperABC(LightningModule, ABC):
    save_ext: str = "wav"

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

    @abstractmethod
    def forward(self, *args, **kwargs) -> Tensor | dict[str, Tensor]:
        """
        Make sure the returns is capatible for `utils.overlap_add`
        """
        ...

    def eval_on(self, dataset: DatasetName, *args, **kwargs):
        return self._eval_functions[dataset](self, *args, **kwargs)

    def save_waveforms(
        self,
        named_waveforms: dict[str, Tensor],
        save_dir: Path,
        sample_rate: int,
    ):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for name, waveform in named_waveforms.items():
            self.io_handler.save_audio(
                save_dir / f"{name}.{self.save_ext}",
                waveform,
                sample_rate
            )