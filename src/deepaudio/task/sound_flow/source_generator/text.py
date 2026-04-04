from torch import nn

from deepaudio.zoo.bert import BERT
from ..protocol import GeneratorByText


class BERTBased(nn.Module, GeneratorByText):
    def __init__(self):
        super().__init__()

        self.model = BERT()

    def generate(self, text):
        return super().generate(text)

