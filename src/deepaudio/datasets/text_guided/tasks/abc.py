from abc import ABC, abstractmethod
from pathlib import Path

import torchaudio

from deepaudio.protocol.dataset import AudioDataset

from ..handler import Handler
from ..protocol import Triplet


class Task(ABC):
    def __init__(self, handler: Handler = None):
        super().__init__()
        if handler is None:
            handler = Handler()

        self.handler = handler

    @abstractmethod
    def build_triplet(
        self,
        dataset: AudioDataset,
    ) -> Triplet:
        ...

    def export(
        self,
        dataset: AudioDataset,
        *,
        save_dir: str | Path = "assets",
    ):
        save_dir = Path(save_dir) / self.__class__.__name__
        save_dir.mkdir(parents=True, exist_ok=True)

        triplet = self.build_triplet(dataset)
        sample_rate = dataset.sample_rate

        torchaudio.save(
            str(save_dir / "input.wav"),
            triplet.input_waveform,
            sample_rate=sample_rate,
        )
        torchaudio.save(
            str(save_dir / "target.wav"),
            triplet.target_waveform,
            sample_rate=sample_rate,
        )
        torchaudio.save(
            str(save_dir / "difference.wav"),
            triplet.target_waveform - triplet.input_waveform,
            sample_rate=sample_rate,
        )
        (save_dir / "prompt.txt").write_text(f"{triplet.prompt}\n", encoding="utf-8")
        return save_dir
# EOF
