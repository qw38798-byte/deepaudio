import inspect
import random
import warnings
from typing import Any, Dict, Iterable, Optional, Literal
from pathlib import Path

from torch import nn, Tensor

from .core import AUGMENT, AugmentRegistry
from .config import AugmentSpec, normalize_augment_specs
from .types import PRESET
from ..utils import save


class AudioAugment(nn.ModuleDict):
    """
    Augmentation pipeline composed from per-op specs.

    Mode:
    - `exclusive`: choose exactly one op each call (weighted by per-op probability `p`)
    - `independent`: apply each op independently with Bernoulli(`p`)
    """

    def __init__(
        self,
        modules: Optional[Dict[AUGMENT | str, nn.Module]] = None,
        *,
        probs: Optional[Dict[AUGMENT | str, float]] = None,
        mode: Literal["exclusive", "independent"] = "exclusive",
    ):
        if modules in (None, {}):
            modules = {"identity": nn.Identity()}

        normalized_modules = {str(k): v for k, v in dict(modules).items()}
        super().__init__(modules=normalized_modules)

        self.mode = mode
        if probs is None:
            probs = {}
        self.probs = {str(k): float(v) for k, v in probs.items()}

    @property
    def augment_list(self):
        return list(self.keys())

    def _get_prob(self, name: str) -> float:
        return self.probs.get(name, 1.0)

    def forward(self, x: Tensor):
        """
        Args:
            x: Tensor shaped like `(..., channels, time)`.
            iid: Legacy override. If not None, all ops run independently with this probability.
        """
        if self.mode == "independent":
            for aug_name in self.augment_list:
                if random.random() < self._get_prob(aug_name):
                    x = self[aug_name](x)
            return x

        if self.mode == "exclusive":
            candidates = []
            weights = []
            for aug_name in self.augment_list:
                p = self._get_prob(aug_name)
                if p <= 0:
                    continue
                candidates.append(aug_name)
                weights.append(p)

            if len(candidates) == 0:
                return x

            aug_name = random.choices(candidates, weights=weights, k=1)[0]
            return self[aug_name](x)

        raise ValueError(f"Unknown augment mode: {self.mode}")

    @classmethod
    def from_specs(
        cls,
        *,
        sample_rate: int,
        specs: Iterable[AugmentSpec | Dict[str, Any]],
        mode: Literal["exclusive", "independent"] = "exclusive",
    ):
        normalized_specs = normalize_augment_specs(specs)

        module_dict: Dict[str, nn.Module] = {}
        probs: Dict[str, float] = {}

        for spec in normalized_specs:
            if not spec.enabled:
                continue
            module = _instantiate_augment(spec.type, sample_rate=sample_rate, **spec.kwargs)
            key = str(spec.type)
            module_dict[key] = module
            probs[key] = float(spec.p)

        return cls(module_dict, probs=probs, mode=mode)

    @classmethod
    def from_preset(
        cls,
        sample_rate: int = 44100,
        name: PRESET = PRESET.CODEC,
        mode: Literal["exclusive", "independent"] = "exclusive",
    ):
        specs = preset_specs(sample_rate=sample_rate, name=name)
        return cls.from_specs(sample_rate=sample_rate, specs=specs, mode=mode)

    def test(
        self,
        waveform: Tensor,
        sample_rate: int = 44100,
        mode: Literal["exclusive", "independent"] = "exclusive",
        *,
        save_dir: Path = None
    ):
        if save_dir is None:
            save_dir = "assets"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for augment_type in self.augment_list:
            module = self[augment_type]
            aug_waveform = module(waveform)
            save(
                f"{save_dir}/{augment_type}.wav",
                aug_waveform, sample_rate=sample_rate
            )


def _instantiate_augment(augment: AUGMENT, *, sample_rate: int, **kwargs) -> nn.Module:
    kwargs = dict(kwargs)
    augment_cls = AugmentRegistry.get(augment)
    signature = inspect.signature(augment_cls.__init__)
    if "sample_rate" in signature.parameters and "sample_rate" not in kwargs:
        kwargs["sample_rate"] = sample_rate
    return augment_cls(**kwargs)


def preset_specs(sample_rate: int = 44100, name: PRESET = PRESET.CODEC) -> list[AugmentSpec]:
    try:
        name = PRESET(name)
    except ValueError:
        warnings.warn(f"task={name}: fallback to broad augment preset.")
        name = None

    if name == PRESET.CODEC:
        return [
            AugmentSpec(type=AUGMENT.GAIN, kwargs={"gain": (0.5, 2.0), "gain_type": "amplitude"}),
            AugmentSpec(type=AUGMENT.TIME_MASKING, kwargs={"time_mask_param": sample_rate}),
            AugmentSpec(type=AUGMENT.PITCH_SHIFT, kwargs={"n_steps": 2}),
            AugmentSpec(type=AUGMENT.REVERB, kwargs={"delay": (0.01, 0.05), "decay": (0.1, 0.5)}),
            AugmentSpec(type=AUGMENT.MP3),
            AugmentSpec(type=AUGMENT.SWAP_CHANNELS),
        ]

    if name == PRESET.MSS:
        return [AugmentSpec(type=AUGMENT.NOISE, kwargs={"snr": (5.0, 15.0)})]

    if name == PRESET.MSR:
        return [
            AugmentSpec(type=AUGMENT.NOISE, kwargs={"snr": (5.0, 15.0)}),
            AugmentSpec(type=AUGMENT.TIME_MASKING, kwargs={"time_mask_param": sample_rate}),
            AugmentSpec(type=AUGMENT.REVERB, kwargs={"delay": (0.01, 0.05), "decay": (0.1, 0.5)}),
            AugmentSpec(type=AUGMENT.MP3),
        ]

    if name is not None:
        warnings.warn(f"task={name}: fallback to broad augment preset.")
    return [
        AugmentSpec(type=AUGMENT.NOISE, kwargs={"snr": (5.0, 15.0)}),
        AugmentSpec(type=AUGMENT.GAIN, kwargs={"gain": (2.0, 4.0), "gain_type": "db"}),
        AugmentSpec(type=AUGMENT.SWAP_CHANNELS),
        AugmentSpec(type=AUGMENT.REVERB, kwargs={"delay": (0.1, 0.5), "decay": (0.1, 0.5)}),
        AugmentSpec(type=AUGMENT.PITCH_SHIFT, kwargs={"n_steps": 2}),
        AugmentSpec(type=AUGMENT.TIME_MASKING, kwargs={"time_mask_param": sample_rate}),
        AugmentSpec(type=AUGMENT.MP3),
    ]


__all__ = ["AudioAugment"]
