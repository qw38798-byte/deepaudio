from torch import nn


from ..protocol import GeneratorByText


class BERTBased(nn.Module, GeneratorByText):
    ...