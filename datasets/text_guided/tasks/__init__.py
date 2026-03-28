from .registry import TaskRegistry
from .inpainting import InpaintingTask
from .separation import SeparationTask
from .recomposition import RecompositionTask

__all__ = [
    "TaskRegistry",
    "InpaintingTask",
    "SeparationTask",
    "RecompositionTask",
]
