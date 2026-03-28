import warnings
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Union, Any, Dict, List

import torch
from torch import nn, Tensor

from deepaudio.model import ModelRegistry, load_weights
from deepaudio.protocol.model import Model

from .base import BaseLightningModule


def exists(val):
    return val is not None


class LightningModuleAdapter(BaseLightningModule):
    model: Model
    def __init__(
        self,
        model_or_dict: Union[nn.Module, Dict[str, Any]] = None,
        checkpoint_path: str = None,
        enable_compile: bool = False,
        **base_kwargs,
    ):
        super().__init__(**base_kwargs)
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
            model_dict = BaseLightningModule._convert_dict_config(model_or_dict)
            model_dict = dict(model_dict)
            model_type = model_dict.pop("model_type")
            model_cls = ModelRegistry.get(model_type)
            model_or_dict = model_cls(**model_dict)

        model = model_or_dict

        if checkpoint_path is not None:
            load_weights(model, checkpoint_path, max_depth=max_depth, **load_weights_kwargs)
        return model

    def move_batch(self, batch: Tensor | Dict | List):
        if isinstance(batch, Tensor):
            return batch.to(self.device)
        elif isinstance(batch, Mapping):
            new_batch = {}
            for k, v in batch.items():
                if isinstance(v, Tensor):
                    v = v.to(self.device)
                new_batch[k] = v
            return new_batch
        else:
            new_batch = []
            for b in batch:
                if isinstance(b, Tensor):
                    b = b.to(self.device)
                new_batch.append(b)
            return new_batch

    @staticmethod
    def freeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
# EOF
