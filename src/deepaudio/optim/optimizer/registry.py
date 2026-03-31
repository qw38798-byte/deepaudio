import inspect
from dataclasses import field, make_dataclass
from typing import Any

import torch.optim as optim
from torch.optim import Optimizer as TorchOptimizer

from deepaudio.utils.registry import RegistryABC
from .abc import OptimizerConfig


class OptimizerConfigRegistry(RegistryABC):
    @staticmethod
    def _resolve_torch_optimizer(name):
        normalized_name = str(name)
        candidate_name = normalized_name[:1].upper() + normalized_name[1:].lower()

        if hasattr(optim, candidate_name):
            optimizer_cls = getattr(optim, candidate_name)
            if inspect.isclass(optimizer_cls) and issubclass(optimizer_cls, TorchOptimizer):
                return optimizer_cls

        for attr_name in dir(optim):
            optimizer_cls = getattr(optim, attr_name)
            if not inspect.isclass(optimizer_cls):
                continue
            if not issubclass(optimizer_cls, TorchOptimizer):
                continue
            if attr_name.lower() == normalized_name.lower():
                return optimizer_cls

        raise KeyError(f"{name} is not registered and does not exist in torch.optim")

    @staticmethod
    def _build_config_class(optimizer_cls):
        field_defs = []
        field_names = []
        signature = inspect.signature(optimizer_cls.__init__)

        for parameter_name, parameter in signature.parameters.items():
            if parameter_name in {"self", "params"}:
                continue

            annotation = parameter.annotation if parameter.annotation is not inspect._empty else Any
            field_names.append(parameter_name)

            if parameter.default is inspect._empty:
                field_defs.append((parameter_name, annotation))
            else:
                field_defs.append((parameter_name, annotation, field(default=parameter.default)))

        def create(self, params, **kwargs):
            optimizer_kwargs = {
                field_name: getattr(self, field_name)
                for field_name in field_names
            }
            optimizer_kwargs |= kwargs
            return optimizer_cls(params, **optimizer_kwargs)

        config_name = f"{optimizer_cls.__name__}Config"
        return make_dataclass(
            config_name,
            field_defs,
            bases=(OptimizerConfig,),
            namespace={"create": create},
        )

    @classmethod
    def get(cls, name):
        if name in cls._registry:
            return super().get(name)
        optimizer_cls = cls._resolve_torch_optimizer(name)
        config_cls = cls._build_config_class(optimizer_cls)
        cls._registry[name] = config_cls
        return config_cls
