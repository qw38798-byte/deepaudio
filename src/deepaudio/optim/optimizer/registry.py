import torch.optim as optim

from deepaudio.utils.registry import RegistryABC


class OptimizerRegistry(RegistryABC):
    @classmethod
    def get(cls, name):
        if name in cls._registry:
            return super().get(name)
        else:
            name = str(name).lower()
            return getattr(optim, name)