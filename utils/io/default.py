import csv
import warnings
from typing import Optional, List
from packaging import version
from pathlib import Path

import torchaudio
from torch import Tensor


class AudioSaver:
    def __init__(self):
        if version.parse(torchaudio.__version__) > version.parse("2.8.0"):
            try:
                self._save_func = torchaudio.save_with_torchcodec
            except AttributeError:
                self._save_func = torchaudio.save
        else:
            self._save_func = torchaudio.save

    def __call__(self, file_path: Path | str, tensor: Tensor, sample_rate: int, **kwargs):
        tensor = tensor.detach().cpu()
        file_path = Path(file_path)
        file_path.parent.mkdir(exist_ok=True, parents=True)

        try:
            self._save_func(str(file_path), tensor, sample_rate, **kwargs)
        except Exception as e:
            warnings.warn(f"Backup save_audio failed: {e}")
            torchaudio.save(str(file_path), tensor, sample_rate, **kwargs)


class CSVSaver:
    def __call__(
        self,
        file_path: str,
        tensor: Tensor,
        row_names: Optional[List[str]] = None,
        column_names: Optional[List[str]] = None
    ):
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)

            if column_names is not None:
                if row_names:
                    writer.writerow([''] + column_names)
                else:
                    writer.writerow(column_names)

            tensor = tensor.detach().cpu()
            for i, row in enumerate(tensor):
                row_data = row.tolist()
                if row_names and i < len(row_names):
                    writer.writerow([row_names[i]] + row_data)
                else:
                    writer.writerow(row_data)
# EOF