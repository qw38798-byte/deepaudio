from typing import Protocol
from enum import StrEnum, auto

from lightning.pytorch.callbacks import Callback


class CallbackConfig(Protocol):
    def create(self) -> Callback:
        ...


class CallbackType(StrEnum):
    CHECKPOINT = auto()
    DEBUG = auto()
    LEARNING_RATE_MONITOR = auto()
    SUMMARY = auto()
