from __future__ import annotations

from argparse import Namespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def _get_model_utils():
    from utils.model_utils import demix, load_start_checkpoint, prefer_target_instrument

    return demix, load_start_checkpoint, prefer_target_instrument


def _get_settings_utils():
    from utils.settings import get_model_from_config, parse_args_inference

    return get_model_from_config, parse_args_inference


class DeepAudioSeparatorBase(nn.Module):
    """Adapter that exposes MSST models through the DeepAudio separator protocol."""

    MODEL_TYPE: str | None = None

    def __init__(
        self,
        *,
        model: nn.Module | None = None,
        config: Any | None = None,
        config_path: str | None = None,
        checkpoint_path: str | None = None,
        device: str | torch.device = "cpu",
        model_type: str | None = None,
    ) -> None:
        super().__init__()

        resolved_model_type = model_type or self.MODEL_TYPE
        if not resolved_model_type:
            raise ValueError("model_type must be provided for DeepAudio separator wrappers.")

        if model is None or config is None:
            if not config_path:
                raise ValueError("config_path is required when model/config are not provided.")
            get_model_from_config, _ = _get_settings_utils()
            model, config = get_model_from_config(resolved_model_type, config_path)

        self.model_type = resolved_model_type
        self.model = model.eval()
        self.config = config
        self.config_path = config_path
        self.checkpoint_path = checkpoint_path
        self.num_channels = int(self._read_config_value("audio", "num_channels", default=2))
        self.sample_rate = int(
            self._read_config_value(
                "audio",
                "sample_rate",
                default=self._read_config_value("training", "samplerate", default=44100),
            )
        )
        _, load_start_checkpoint, prefer_target_instrument = _get_model_utils()
        self.sources = list(prefer_target_instrument(config))
        self._runtime_device = torch.device(device)

        if checkpoint_path:
            args = self._build_inference_args(
                model_type=resolved_model_type,
                config_path=config_path,
                checkpoint_path=checkpoint_path,
            )
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
            load_start_checkpoint(args, self.model, checkpoint, type_="inference")

        self.model.to(self._runtime_device)

    @classmethod
    def from_version(cls, version: str) -> "DeepAudioSeparatorBase":
        """
        Build a wrapper from `config_path[::checkpoint_path[::device]]`.
        """
        config_path, checkpoint_path, device = cls._parse_version(version)
        return cls(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            device=device,
        )

    @staticmethod
    def _parse_version(version: str) -> tuple[str, str | None, str]:
        parts = [part.strip() for part in version.split("::")]
        if not parts or not parts[0]:
            raise ValueError("version must include a config path.")
        config_path = parts[0]
        checkpoint_path = parts[1] if len(parts) > 1 and parts[1] else None
        device = parts[2] if len(parts) > 2 and parts[2] else "cpu"
        return config_path, checkpoint_path, device

    @staticmethod
    def _build_inference_args(
        *,
        model_type: str,
        config_path: str | None,
        checkpoint_path: str | None,
    ) -> Namespace:
        _, parse_args_inference = _get_settings_utils()
        return parse_args_inference(
            {
                "model_type": model_type,
                "config_path": config_path,
                "start_check_point": checkpoint_path or "",
            }
        )

    def _read_config_value(self, section: str, key: str, *, default: Any) -> Any:
        section_value = getattr(self.config, section, None)
        if section_value is None and isinstance(self.config, dict):
            section_value = self.config.get(section)
        if section_value is None:
            return default
        if isinstance(section_value, dict):
            return section_value.get(key, default)
        return getattr(section_value, key, default)

    def _separate_single(self, mixture: torch.Tensor) -> dict[str, torch.Tensor]:
        demix, _, _ = _get_model_utils()
        mixture_cpu = mixture.detach().to("cpu", dtype=torch.float32)
        separated = demix(
            self.config,
            self.model,
            mixture_cpu.numpy(),
            self._runtime_device,
            model_type=self.model_type,
            pbar=False,
        )

        if isinstance(separated, np.ndarray):
            if len(self.sources) != 1:
                raise ValueError(
                    f"Model '{self.model_type}' returned ndarray output with {len(self.sources)} sources configured."
                )
            separated = {self.sources[0]: separated}

        target_device = mixture.device
        return {
            source: torch.as_tensor(waveform, dtype=mixture.dtype, device=target_device)
            for source, waveform in separated.items()
        }

    def forward(self, mixture: torch.Tensor) -> dict[str, torch.Tensor]:
        if mixture.ndim == 2:
            return self._separate_single(mixture)

        if mixture.ndim != 3:
            raise ValueError("mixture must have shape (channels, samples) or (batch, channels, samples).")

        per_item = [self._separate_single(sample) for sample in mixture]
        return {
            source: torch.stack([item[source] for item in per_item], dim=0)
            for source in self.sources
        }

    def to(self, *args: Any, **kwargs: Any) -> "DeepAudioSeparatorBase":
        super().to(*args, **kwargs)
        device = kwargs.get("device")
        if device is None and args:
            candidate = args[0]
            if isinstance(candidate, (str, torch.device)):
                device = candidate
        if device is not None:
            self._runtime_device = torch.device(device)
        else:
            self._runtime_device = self._infer_model_device()
        return self

    def _infer_model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")


class MDX23CSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "mdx23c"


class HTDemucsSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "htdemucs"


class SegmModelsSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "segm_models"


class TorchsegSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "torchseg"


class SwinUperNetSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "swin_upernet"


class ConformerSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "conformer"


class MoisesLightSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "moises_light"


class ExperimentalMDX23CSTHTSeparator(DeepAudioSeparatorBase):
    MODEL_TYPE = "experimental_mdx23c_stht"
