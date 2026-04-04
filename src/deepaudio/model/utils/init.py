import torch
from torch import nn


def zero_init(module: nn.Module):
    for param in module.parameters():
        nn.init.zeros_(param)