from pathlib import Path
from typing import List, Optional, Protocol
from torch import Tensor


class AudioSaverProtocol(Protocol):
    def __call__(
        self,
        file_path: Path | str,
        tensor: Tensor,
        sample_rate: int,
        **kwargs
    ) -> None:
        ...


class CSVSaverProtocol(Protocol):
    def __call__(
        self,
        file_path: str,
        tensor: Tensor,
        row_names: Optional[List[str]] = None,
        column_names: Optional[List[str]] = None,
        **kwarg,
    ) -> None:
        ...
