from typing import Any, Dict
from collections.abc import Mapping

import torch
import onnxruntime as ort
from torch import nn

from deepaudio.protocol.model import Model

from ..types import ModelName
from ..utils.registry import ModelRegistry


def load_weights(
    model: nn.Module,
    checkpoint_or_path: str | Dict[str, Any],
    old_to_new_keys: Dict[str, str] = {},
    max_depth: int | None = None,
):
    if not isinstance(checkpoint_or_path, Mapping):
        checkpoint: Dict[str, Any] = torch.load(
            checkpoint_or_path,
            map_location="cpu",
            weights_only=False,
        )
    else:
        checkpoint = checkpoint_or_path

    if "state_dict" in checkpoint.keys():
        print(f"Seems to load from a lightning checkpoint...")
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    new_state_dict = {}

    prefixes_to_remove = [
        "model._orig_mod.",
        "model.",
        "_orig_mod.",
    ]

    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes_to_remove:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
                break
        new_state_dict[new_key] = value

    for old_key, new_key in old_to_new_keys.items():
        new_state_dict[new_key] = new_state_dict[old_key]
        new_state_dict.pop(old_key)

    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)

    if missing_keys:
        missing_keys = _truncate_keys(missing_keys, max_depth)
        print(f"Missing keys: {missing_keys}")

    if unexpected_keys:
        unexpected_keys = _truncate_keys(unexpected_keys, max_depth)
        print(f"Unexpected keys: {unexpected_keys}")

    print("Model loaded successfully!")


def _truncate_keys(keys: list[str], max_depth: int | None):
    if max_depth is None:
        return keys
    if max_depth <= 0:
        return []

    truncated = set()
    for key in keys:
        parts = key.split(".")
        truncated.add(".".join(parts[:max_depth]))
    return sorted(truncated)


def load_model(
    name: ModelName,
    config: Any = None,
    checkpoint_path: str = None,
    old_to_new_keys: Dict[str, str] = {},
) -> Model:
    cls = ModelRegistry.get(name)

    if config is None and hasattr(cls, "Config"):
        config = cls.Config()

        if checkpoint_path is None and hasattr(cls, "default_checkpoint_path"):
            checkpoint_path = cls.default_checkpoint_path

    if config is None:
        model = cls()
    else:
        model = cls(config)

    if checkpoint_path is not None:
        load_weights(model, checkpoint_path, old_to_new_keys)
    return model


def translate_lightning_checkpoint(
    state_dict: Dict[str, Any],
):
    if "state_dict" in state_dict.keys():
        cur_state_dict = state_dict["state_dict"]
    else:
        cur_state_dict = state_dict

    new_state_dict = {}

    for key, value in cur_state_dict.items():
        new_key = key.replace("_orig_mod.", "")
        new_state_dict[new_key] = value

    return new_state_dict


def load_onnx_model(model_path: str, device: str = 'cpu') -> Any:
    """
    Load ONNX model and create inference session.

    Parameters:
    ----------
    model_path : str
        Path to ONNX model file
    device : str
        Device to use for inference ('cpu' or 'cuda')

    Returns:
    -------
    onnxruntime.InferenceSession
        ONNX inference session
    """
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if 'cuda' in device:
        providers = [
            'CUDAExecutionProvider'
        ]
    else:
        providers = ['CPUExecutionProvider']
    print(providers, device)
    try:
        # Create inference session
        session = ort.InferenceSession(
            model_path,
            providers=providers,
            sess_options=session_options
        )

        return session

    except Exception as e:
        raise RuntimeError(f"Failed to load ONNX model from {model_path}: {str(e)}")
# EOF
