from typing import Literal
from dataclasses import dataclass

from .types import SOURCE
from .operation.abc import Operation


@dataclass
class Instruction:
    scope: Literal["for", "except"]
    source: SOURCE
    operation: Operation
