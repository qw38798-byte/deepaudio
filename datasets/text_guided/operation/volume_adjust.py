import re
import math
import random

import torch
from torch import Tensor

from .abc import Operation, ParamSchema
from ..registry import OperationRegistry
from ..types import OPERATION


@OperationRegistry.register(OPERATION.VOLUME_ADJUST)
class VolumeAdjust(Operation):
    """Concrete operation for volume adjustment."""
    _SCHEMA = {
        'format': '{op}: change={change}',
        'params': [
            ParamSchema(
                name='change',
                pattern=r'([+-]?\d+)(%)?(dB)?',
                description='Change amount, e.g., +50 (dB) or +50%'
            )
        ],
    }
    _MAX_DB: int = -3
    _MIN_CHANGE_DB: int = 1
    _MAX_CHANGE_DB: int = 15

    def __init__(self, change: str,):
        super().__init__()
        self.change = change
        self.factor = self._parse_change(change)

    @classmethod
    def from_standard_str(cls, standard_instruction: str) -> 'VolumeAdjust':
        # Use the parent class's utility method for parsing
        params = cls._parse_standard_instruction(standard_instruction)
        # Create and return an instance
        return cls(change=params['change'])

    def to_standard_str(self) -> str:
        return f'{self.name}: change={self.change}'

    def to_natural_str(self) -> str:
        change_str = self.change

        sign = ""
        if change_str[0] in ['+', '-']:
            sign = change_str[0]
            change_str = change_str[1:]

        i = 0
        while i < len(change_str) and change_str[i].isdigit():
            i += 1

        value = change_str[:i] if i > 0 else ""
        unit = change_str[i:] if i < len(change_str) else ""

        if sign == '+' or sign == '':
            verbs = ["increase", "raise"]
            verb = random.choice(verbs)
        elif sign == '-':
            verbs = ["decrease", "reduce", "lower"]
            verb = random.choice(verbs)

        if unit == 'dB':
            unit_phrase = f"{value} decibels" if value != "1" else "1 decibel"
        elif unit == '%':
            unit_phrase = f"{value}%"
        else:
            unit_phrase = f"{value} {unit}" if unit else value

        return f"{verb} the volume by {unit_phrase}"

    def apply_(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Adjusts the volume of the waveform based on the target factor,
        then applies a simple peak limiter to avoid clipping artifacts.

        Args:
            waveform: Input audio tensor of shape (samples,) or (channels, samples).

        Returns:
            The volume-adjusted audio tensor, guaranteed to be within [-1, 1].
        """
        return apply_with_limiter_(waveform, linear_gain=self.factor)

    @staticmethod
    def _parse_change(change_str: str) -> float:
        """
        Parses a change string and returns the corresponding linear scaling factor.
        
        Supports:
        - Percentage changes: '+50%' -> linear factor 1.5
        - Decibel changes: '+6dB' -> linear factor ≈ 1.995 (10^(6/20))
        
        Args:
            change_str: Change string in format '[+-]value[%|dB]' (e.g., '+50%', '-3dB', '+6')
            
        Returns:
            Linear scaling factor to multiply the audio waveform.
            
        Raises:
            ValueError: If the format is invalid.
        """
        # Regular expression to capture value and optional unit
        # Supports decimal values like '+3.5dB' or '-12.5%'
        match = re.match(r'([+-]?\d+(?:\.\d+)?)(%|dB)?', change_str)

        if not match:
            raise ValueError(f'Invalid change format: {change_str}')

        value = float(match.group(1))  # Convert to float for decimal support
        unit = match.group(2)  # Could be '%', 'dB', or None

        if unit == '%':
            # Percentage: +50% means multiply amplitude by 1.5
            return 1.0 + value / 100.0
        elif unit == 'dB' or unit is None:
            # Decibel: +6dB means multiply amplitude by 10^(6/20) ≈ 2.0
            # If no unit specified, assume dB (common in audio processing)
            if unit is None:
                # Optional: warn about implicit dB assumption
                import warnings
                warnings.warn(
                    f"No unit specified in '{change_str}', assuming dB. "
                    "For clarity, use explicit 'dB' or '%' suffix.",
                    UserWarning
                )
            # Convert dB to linear factor: factor = 10^(dB/20)
            return 10 ** (value / 20.0)
        else:
            # This shouldn't happen with current regex, but kept for safety
            raise ValueError(f'Unsupported unit: {unit}')

    @classmethod
    def generate_for(cls, waveform: Tensor):
        current_peak = waveform.abs().max().item()
        current_peak_db = 20 * math.log10(current_peak + 1e-5)
        max_increase_db = cls._MAX_DB - current_peak_db

        is_increase = random.random() > 0.5
        if max_increase_db < cls._MIN_CHANGE_DB:
            is_increase = False

        if is_increase:
            max_increase_db = int(min(max_increase_db, cls._MAX_CHANGE_DB))
            change_db = random.randint(cls._MIN_CHANGE_DB, max_increase_db)
        else:
            change_db = random.randint(-cls._MAX_CHANGE_DB, -cls._MIN_CHANGE_DB)

        use_percent = random.random() > 0.5
        if use_percent:
            change_per = 100 * (10**(change_db / 20) - 1)
            rounded_percentage = round(change_per / 20) * 20
            value = max(20, min(100, rounded_percentage))
            unit = "%"
        else:
            value = change_db
            unit = "dB"
        return cls(change=f"{value}{unit}")


def apply_with_limiter_(
    waveform: torch.Tensor,
    linear_gain: float,
    ) -> torch.Tensor:
    waveform.mul_(linear_gain)
    peak = waveform.abs().max()
    if peak > 1:
        waveform.div_(peak)
    return waveform
