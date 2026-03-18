import sys
from typing import Literal, List

import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import Callback


class DebugCallback(Callback):
    def __init__(
        self,
        monitors: List[Literal["unused", "inf", "nan"]] = ["unused", "inf", "nan"],
    ):
        super().__init__()
        self.monitors = monitors

    def on_after_backward(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        if len(self.monitors) == 0:
            return

        flag = False

        for name, param in pl_module.named_parameters():
            if not param.requires_grad:
                continue

            if "unused" in self.monitors and param.grad is None:
                print(f"Unused parameter: {name}")
                flag = True
            elif "nan" in self.monitors and torch.isnan(param.grad).any():
                print(f"NaN found in parameter: {name}")
                flag = True
            elif "inf" in self.monitors and torch.isinf(param.grad).any():
                print(f"Inf found in parameter: {name}")
                flag = True

            if flag:
                sys.exit()
# EOF