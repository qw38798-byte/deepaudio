import torch.nn as nn

from .model import BSConformerModel


class BSConformer(nn.Module):
    num_channels: int = 2
    sample_rate: int = 44100

    def __init__(self, model_path=None, config_path=None, device='cpu'):
        super().__init__()
        self._model = BSConformerModel(model_path=model_path, config_path=config_path, device=device)
        self.num_channels = self._model.num_channels
        self.sample_rate = self._model.sample_rate

    @property
    def sources(self):
        return self._model.sources

    def forward(self, mixture):
        return self._model.forward(mixture)
