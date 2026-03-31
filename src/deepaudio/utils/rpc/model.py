import importlib
from typing import Any

import torch
from torch import Tensor, nn


def resolve_factory(factory: str):
    if ":" not in factory:
        raise ValueError("`factory` must be in format '<module>:<attr>'")
    module_name, attr_name = factory.split(":", 1)
    module = importlib.import_module(module_name)
    if not hasattr(module, attr_name):
        raise AttributeError(f"'{module_name}' has no attribute '{attr_name}'")
    return getattr(module, attr_name)


def infer_state_dict(blob: Any, key: str | None) -> dict[str, Any]:
    if key is not None:
        if not isinstance(blob, dict) or key not in blob:
            raise KeyError(f"checkpoint_key='{key}' not found in checkpoint")
        state_dict = blob[key]
        if not isinstance(state_dict, dict):
            raise TypeError(f"checkpoint['{key}'] is not a state_dict dict")
        return state_dict

    if isinstance(blob, dict):
        if all(isinstance(v, Tensor) for v in blob.values()):
            return blob
        for candidate in ("state_dict", "model", "module", "net"):
            maybe = blob.get(candidate)
            if isinstance(maybe, dict) and all(isinstance(v, Tensor) for v in maybe.values()):
                return maybe
    raise ValueError(
        "Cannot infer state_dict from checkpoint. "
        "Please pass --checkpoint-key explicitly."
    )


def load_model(
    factory: str,
    factory_kwargs: dict[str, Any],
    checkpoint: str | None,
    checkpoint_key: str | None,
    strict: bool,
    device: torch.device,
) -> nn.Module:
    obj = resolve_factory(factory)
    if isinstance(obj, nn.Module):
        model = obj
    elif callable(obj):
        model = obj(**factory_kwargs)
    else:
        raise TypeError("factory target must be an nn.Module instance or a callable")

    if not isinstance(model, nn.Module):
        raise TypeError("factory did not produce an nn.Module")

    if checkpoint is not None:
        blob = torch.load(checkpoint, map_location="cpu")
        state_dict = infer_state_dict(blob, checkpoint_key)
        model.load_state_dict(state_dict, strict=strict)

    model.eval()
    model.to(device)
    return model
# EOF