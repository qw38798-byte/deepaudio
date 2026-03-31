import sys
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

import torch
from lightning.pytorch.callbacks import Callback

if TYPE_CHECKING:
    from lightning import pytorch as pl

from deepaudio.protocol.lightning import CallbackType

from .registry import CallbackConfigRegistry


class DebugCheck(StrEnum):
    UNUSED = auto()
    NAN = auto()
    INF = auto()


class DebugCallback(Callback):
    def __init__(
        self,
        debug_checks: tuple[DebugCheck, ...] = (
            DebugCheck.UNUSED,
            DebugCheck.NAN,
            DebugCheck.INF,
        ),
    ):
        super().__init__()
        self.checks = debug_checks

    def on_after_backward(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"):
        if len(self.checks) == 0:
            return

        found_issue = False

        for parameter_name, parameter in pl_module.named_parameters():
            if not parameter.requires_grad:
                continue

            if DebugCheck.UNUSED in self.checks and parameter.grad is None:
                print(f"Unused parameter: {parameter_name}")
                found_issue = True
            elif DebugCheck.NAN in self.checks and torch.isnan(parameter.grad).any():
                print(f"NaN found in parameter: {parameter_name}")
                found_issue = True
            elif DebugCheck.INF in self.checks and torch.isinf(parameter.grad).any():
                print(f"Inf found in parameter: {parameter_name}")
                found_issue = True

            if found_issue:
                sys.exit()


@CallbackConfigRegistry.register(CallbackType.DEBUG)
@dataclass
class DebugCallbackConfig:
    debug_checks: tuple[DebugCheck, ...] = (
        DebugCheck.UNUSED,
        DebugCheck.NAN,
        DebugCheck.INF,
    )

    def create(self) -> Callback:
        return DebugCallback(debug_checks=self.debug_checks)
# EOF
