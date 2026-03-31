from dataclasses import dataclass, field
from enum import StrEnum, auto


class InputFormat(StrEnum):
    COMPLEX_SPECTRUM = auto()
    MAGNITUDE_SPECTRUM = auto()
    MAGNITUDE_PHASE = auto()

    @property
    def channel_scale(self) -> int:
        match self:
            case InputFormat.COMPLEX_SPECTRUM:
                return 2
            case InputFormat.MAGNITUDE_SPECTRUM:
                return 1
            case InputFormat.MAGNITUDE_PHASE:
                return 3


class OutputFormat(StrEnum):
    COMPLEX_SPECTRUM = auto()
    COMPLEX_MASK = auto()
    MAGNITUDE_SPECTRUM = auto()
    MAGNITUDE_MASK_PHASE_RESIDUAL = auto()

    @property
    def channel_scale(self) -> int:
        match self:
            case OutputFormat.COMPLEX_SPECTRUM | OutputFormat.COMPLEX_MASK:
                return 2
            case OutputFormat.MAGNITUDE_SPECTRUM:
                return 1
            case OutputFormat.MAGNITUDE_MASK_PHASE_RESIDUAL:
                return 4


@dataclass
class STFTConfig:
    n_fft: int = 2048
    hop_length: int | None = None
    win_length: int | None = None
    center: bool = True
    normalized: bool = True
    pad_mode: str = "reflect"

    def __post_init__(self) -> None:
        if self.win_length is None:
            self.win_length = self.n_fft
        if self.hop_length is None:
            self.hop_length = self.win_length // 4


@dataclass
class Config:
    stft_config: STFTConfig = field(default_factory=STFTConfig)
    input_format: InputFormat = InputFormat.COMPLEX_SPECTRUM
    output_format: OutputFormat = OutputFormat.COMPLEX_SPECTRUM

    def __post_init__(self):
        assert self.input_format in InputFormat, f"Invalid input format: {self.input_format}"
        assert self.output_format in OutputFormat, f"Invalid output format: {self.output_format}"

    @classmethod
    def from_kwargs(
        cls,
        *,
        input_format: InputFormat | str = InputFormat.COMPLEX_SPECTRUM,
        output_format: OutputFormat | str = OutputFormat.COMPLEX_SPECTRUM,
        n_fft: int = 2048,
        hop_length: int | None = None,
        win_length: int | None = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
    ) -> "Config":
        if isinstance(input_format, str):
            input_format = InputFormat(input_format)
        if isinstance(output_format, str):
            output_format = OutputFormat(output_format)

        return cls(
            stft_config=STFTConfig(
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                center=center,
                normalized=normalized,
                pad_mode=pad_mode,
            ),
            input_format=input_format,
            output_format=output_format,
        )
