from enum import StrEnum, auto

from ..utils.registry import RegistryABC


class PretrainedModelRegistry(RegistryABC):
    ...


class ZooName(StrEnum):
    SSAST: str = auto()
    DAC: str = auto()
# EOF