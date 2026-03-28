from abc import abstractmethod
from typing import Dict

from torch import Tensor
from torchaudio.functional import resample

from .types import DatasetName
from .base import Base


class DatasetProcessor:
    def __init__(self, base: Base):
        self.base = base

    @property
    def sample_rate(self):
        return self.base.config.sample_rate

    @property
    def duration(self):
        return self.base.config.duration

    @property
    def sad(self):
        return self.base.sad

    @abstractmethod
    def process(self, *args, **kwargs):
        pass

    def resample(self, waveform: Tensor, sample_rate: int):
        if sample_rate != self.sample_rate:
            waveform = resample(waveform, sample_rate, self.sample_rate)
        return waveform

    def source_activity_detect(self, waveform: Tensor):
        return self.sad(waveform)[0].unbind(dim=1) # [(num_channels, win_length)]


class ProcessorRegistry:
    _registry: Dict[str, DatasetProcessor] = {}

    @classmethod
    def register(cls, dataset_name: str):
        def decorator(processor_class):
            cls._registry[dataset_name] = processor_class
            return processor_class
        return decorator

    @classmethod
    def get_processor(cls, dataset: DatasetName, base: Base) -> DatasetProcessor:
        if dataset not in cls._registry:
            raise ValueError(f"No processor registered for dataset: {dataset}")
        return cls._registry[dataset](base)

    @classmethod
    def list_processors(cls):
        return list(cls._registry.keys())
# EOF