import warnings
from dataclasses import asdict, is_dataclass
from typing import Union, Any, Dict

import torch
from torch import nn

from deepaudio.model import ModelRegistry, load_weights
from deepaudio.protocol.model import Model

from .module import LightningModule


def exists(val):
    return val is not None


class LightningModuleAdapter(LightningModule):
    model: Model
    def __init__(
        self,
        model_or_dict: Union[nn.Module, Dict[str, Any]] = None,
        checkpoint_path: str = None,
        enable_compile: bool = False,
        **lightning_module_kwargs,
    ):
        super().__init__(**lightning_module_kwargs)
        self.save_hyperparameters('checkpoint_path')
        self.model = self.create_model(model_or_dict, checkpoint_path)
        self.enable_compile = enable_compile
        self._compiled = False

        if hasattr(self.model, "config") and is_dataclass(self.model.config):
            self.hparams.update({'model': asdict(self.model.config)})
        else:
            warnings.warn(
                f"{type(model_or_dict)} does not have a config yet."
            )

    def configure_model(self):
        if self.enable_compile and not self._compiled:
            self.model = torch.compile(self.model)
            self._compiled = True

    def configure_optimizers(self):
        optimizer = self.create_optimizer(self.model.parameters())
        scheduler = self.create_scheduler(optimizer)
        return self.build_optimizer_config(optimizer, scheduler, name="adapter")

    @staticmethod
    def create_model(
        model_or_dict: Union[nn.Module, Dict[str, Any]],
        checkpoint_path: str = None,
        max_depth: int = 1,
        **load_weights_kwargs
    ):
        if model_or_dict is None:
            raise ValueError("`model_or_dict` must be provided.")

        if not isinstance(model_or_dict, nn.Module):
            model_dict = LightningModule._convert_dict_config(model_or_dict)
            model_dict = dict(model_dict)
            model_type = model_dict.pop("model_type")
            model_cls = ModelRegistry.get(model_type)
            model_or_dict = model_cls(**model_dict)

        model = model_or_dict

        if checkpoint_path is not None:
            load_weights(model, checkpoint_path, max_depth=max_depth, **load_weights_kwargs)
        return model

    @staticmethod
    def freeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
# EOF
