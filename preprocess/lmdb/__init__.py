from .types import DatasetName
from .registry import ProcessorRegistry
from .base import Base
from .daps import DAPSProcessor
from .jamendo import JAMENDOProcessor
from .musdb_hq import MUSDBHQProcessor
from .vctk import VCTKProcessor
from .a2b import A2BProcessor
from .audioset import AudioSetProcessor
from .common_voice import CommonVoiceProcessor
from .dac import DACProcessor

__all__ = [
    "DatasetName",
    "ProcessorRegistry",
    "Base",
]