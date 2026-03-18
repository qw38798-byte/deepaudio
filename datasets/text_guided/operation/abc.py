from abc import ABC, abstractmethod
from typing import Dict, Any, ClassVar, Literal
from dataclasses import dataclass
import re

from torch import Tensor


@dataclass
class ParamSchema:
    """Schema definition for a parameter."""
    name: str          # Parameter name, e.g., 'change'
    pattern: str       # Regex pattern to match the value, e.g., r'([+-]?\d+)%?'
    description: str   # Human-readable description


class OperationABC(ABC):
    _registered_name: str # Be registered automaticly
    """Abstract base class for all audio editing operations."""
    # Class constant: defines the standard instruction schema for this operation
    _SCHEMA: ClassVar[Dict[Literal["format", "params"], Any]] = {
        'format': '{op}: {param}',  # Instruction template
        'params': [  # List of parameters
            ParamSchema(name='param', pattern=r'[^ ]+', description='Operation parameter'),
        ],
    }

    @classmethod
    @abstractmethod
    def from_standard_str(cls, standard_instruction: str) -> 'OperationABC':
        """
        Class Method: Creates an instance by parsing a STANDARD instruction string.
        This is the mandatory factory method.
        """
        pass

    @abstractmethod
    def to_standard_str(self) -> str:
        """Instance Method: Converts the operation (with parameters) back to a STANDARD instruction string."""
        pass

    @abstractmethod
    def apply_(self, *args, **kwargs): ...

    @abstractmethod
    def apply(self, *args, **kwargs): ...

    # === Optional Generic Parsing Utility ===
    @classmethod
    def _parse_standard_instruction(cls, instruction: str) -> Dict[str, str]:
        """
        Generic parser using the class's _SCHEMA.
        Returns a dictionary of extracted parameters.
        """
        schema = cls._SCHEMA
        pattern: str = schema['format']

        # Build regex: replace placeholders like {op} with corresponding patterns
        # Simplified for example. Could be dynamically built from _SCHEMA['params']
        regex_pattern = pattern.replace('{op}', cls._registered_name.value)

        for param in schema['params']:
            placeholder = '{' + param.name + '}'
            regex_pattern = regex_pattern.replace(placeholder, f'({param.pattern})')

        match = re.match(regex_pattern + '$', instruction.strip())  # Strict full-line match
        if not match:
            raise ValueError(
                f'Invalid instruction format. Expected: {regex_pattern}. Received: {instruction}'
            )

        # Extract parameters
        params = {}
        for i, param in enumerate(schema['params'], start=1):  # group 0 is the full match
            params[param.name] = match.group(i)

        return params

    @property
    def name(self):
        return self._registered_name


class Operation(OperationABC):
    @abstractmethod
    def apply_(self, waveform: Tensor):
        pass

    def apply(self, waveform: Tensor):
        return self.apply_(waveform.clone())

    @classmethod
    def generate_for(cls, waveform: Tensor):
        return cls()
