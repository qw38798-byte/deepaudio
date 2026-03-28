from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .core.types import AugmentType


@dataclass(eq=False)
class AugmentSpec:
    """
    A single augmentation spec.

    Example:
        AugmentSpec(type="noise", kwargs={"snr": (5.0, 15.0)}, p=0.5)
    """

    type: AugmentType | str
    kwargs: dict[str, Any] = field(default_factory=dict)
    p: float = 1.0
    enabled: bool = True

    def __post_init__(self):
        self.type = str(self.type)
        if self.kwargs is None:
            self.kwargs = {}
        self.kwargs = dict(self.kwargs)
        self.p = float(self.p)


def normalize_augment_specs(
    specs: Iterable[AugmentSpec | Mapping[str, Any]],
) -> list[AugmentSpec]:
    """
    Normalize list-like specs to `AugmentSpec`.

    Accepted mapping keys:
    - `type` (preferred)
    - `augment`
    - `op`
    """
    normalized: list[AugmentSpec] = []
    for spec in specs:
        if isinstance(spec, AugmentSpec):
            normalized.append(spec)
            continue

        if not isinstance(spec, Mapping):
            raise TypeError(f"Unsupported augment spec type: {type(spec).__name__}")

        augment_type = spec.get("type", spec.get("augment", spec.get("op")))
        if augment_type is None:
            raise ValueError(f"Missing `type` in augment spec: {spec}")

        normalized.append(
            AugmentSpec(
                type=augment_type,
                kwargs=spec.get("kwargs", {}),
                p=spec.get("p", 1.0),
                enabled=spec.get("enabled", True),
            )
        )
    return normalized


__all__ = ["AugmentSpec", "normalize_augment_specs"]
