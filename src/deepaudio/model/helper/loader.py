from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from deepaudio.protocol.model import Model, ModelName

from ..utils import ModelRegistry


@dataclass
class LoadModelResult:
    model: Model
    missing_keys: list[str] | None = None
    unexpected_keys: list[str] | None = None


class ModelLoader:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def log(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def _instantiate_model(
        self,
        model_or_name: nn.Module | ModelName,
        **model_kwargs,
    ) -> Model:
        if isinstance(model_or_name, nn.Module):
            assert model_kwargs == {}, "model_kwargs must be empty if model_or_name is an nn.Module"
            return model_or_name
        return ModelRegistry.get(model_or_name)(**model_kwargs)

    @staticmethod
    def _instantiate_checkpoint(
        checkpoint_or_path: dict[str, Any] | str,
    ):
        if isinstance(checkpoint_or_path, dict):
            return checkpoint_or_path
        return torch.load(
            checkpoint_or_path,
            map_location="cpu",
            weights_only=False,
        )

    def _format_checkpoint(
        self,
        checkpoint: dict[str, Any],
    ):
        if "state_dict" in checkpoint.keys():
            checkpoint = checkpoint["state_dict"]
            self.log("Loaded from a lightning checkpoint...")

        prefixes_to_remove = [
            "model._orig_mod.",
            "_orig_mod.",
            "model.",
        ]

        new_state_dict = {}
        for key, value in checkpoint.items():
            new_key = key
            for prefix in prefixes_to_remove:
                if key.startswith(prefix):
                    new_key = key[len(prefix):]
                    break
            new_state_dict[new_key] = value
        return new_state_dict

    @staticmethod
    def _update_checkpoint(
        state_dict: dict[str, Any],
        old_to_new_keys: dict[str, str],
    ):
        for old_key, new_key in old_to_new_keys.items():
            state_dict[new_key] = state_dict[old_key]
            state_dict.pop(old_key)
        return state_dict

    def load(
        self,
        model_or_name: nn.Module | ModelName,
        checkpoint_or_path: str | dict[str, Any] | None = None,
        old_to_new_keys: dict[str, str] | None = None,
        **model_kwargs,
    ) -> LoadModelResult:
        if old_to_new_keys is None:
            old_to_new_keys = {}

        model = self._instantiate_model(model_or_name, **model_kwargs)

        if checkpoint_or_path is None:
            return LoadModelResult(
                model=model,
                missing_keys=None,
                unexpected_keys=None,
            )

        checkpoint = self._instantiate_checkpoint(checkpoint_or_path)
        checkpoint = self._format_checkpoint(checkpoint)
        checkpoint = self._update_checkpoint(checkpoint, old_to_new_keys)

        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint,
            strict=False,
        )

        if missing_keys is not None:
            missing_keys = self.summarize_keys(missing_keys)
            self.log("Missing keys:", missing_keys)

        if unexpected_keys is not None:
            unexpected_keys = self.summarize_keys(unexpected_keys)
            self.log("Unexpected keys:", unexpected_keys)

        return LoadModelResult(
            model=model,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
        )

    @classmethod
    def load_model(
        cls,
        model_or_name: nn.Module | ModelName,
        checkpoint_or_path: str | dict[str, Any] | None = None,
        old_to_new_keys: dict[str, str] | None = None,
        **model_kwargs,
    ) -> LoadModelResult:
        return cls().load(
            model_or_name,
            checkpoint_or_path=checkpoint_or_path,
            old_to_new_keys=old_to_new_keys,
            **model_kwargs,
        )

    @staticmethod
    def summarize_keys(keys: list[str], max_depth: int | None = None):
        if max_depth is None:
            return keys
        if max_depth <= 0:
            return []

        truncated = set()
        for key in keys:
            parts = key.split(".")
            truncated.add(".".join(parts[:max_depth]))
        return sorted(truncated)

    @staticmethod
    def load_onnx_session(model_path: str, device: str = "cpu"):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "onnxruntime is required only for ONNX inference. "
                "Install it before calling `load_onnx_session`."
            ) from exc

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if "cuda" in device:
            providers = ["CUDAExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        try:
            return ort.InferenceSession(
                model_path,
                providers=providers,
                sess_options=session_options,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load ONNX model from {model_path}: {str(e)}")
