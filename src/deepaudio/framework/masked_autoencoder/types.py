from enum import StrEnum, auto


class TaskType(StrEnum):
    CLS: str = auto()
    REG: str = auto()
    INFO_NCE: str = auto()