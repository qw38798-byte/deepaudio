from pathlib import Path
from typing import Optional, List

from torch import Tensor

from .protocol import AudioSaverProtocol, CSVSaverProtocol
from .default import AudioSaver, CSVSaver


class IOHandler:
    def __init__(
        self,
        audio_saver: Optional[AudioSaverProtocol] = None,
        csv_saver: Optional[CSVSaverProtocol] = None,
    ):
        self.audio_saver = audio_saver or AudioSaver()
        self.csv_saver = csv_saver or CSVSaver()

    def save_audio(
        self,
        file_path: Path | str, tensor: Tensor, sample_rate: int,
        **kwargs
    ):
        return self.audio_saver(file_path, tensor, sample_rate, **kwargs)

    def save_csv(
        self,
        file_path: str,
        tensor: Tensor,
        row_names: Optional[List[str]] = None,
        column_names: Optional[List[str]] = None
    ):
        return self.csv_saver(file_path, tensor, row_names, column_names)
# EOF