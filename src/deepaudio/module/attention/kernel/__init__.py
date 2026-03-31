import os
import warnings
from typing import Literal
from enum import StrEnum, auto

from .torch import Torch

try:
    from .flash import Flash
    _FLASH_IMPORT_ERROR = None
except Exception as e:
    Flash = None
    _FLASH_IMPORT_ERROR = e

class KernelBackend(StrEnum):
    AUTO = auto()
    FLASH = auto()
    TORCH = auto()

_VALID_BACKENDS = {"auto", "flash", "torch"}
_ENV_KEY = "DEEPAUDIO_ATTENTION_BACKEND"
_FALLBACK_MESSAGE = (
    "Flash Attention backend requested but unavailable. "
    "Install via `pip install flash-attn --no-build-isolation`."
)


def _normalize_backend(backend: str) -> str:
    backend = backend.strip().lower()
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported attention backend `{backend}`. "
            f"Expected one of: {sorted(_VALID_BACKENDS)}."
        )
    return backend


def _env_backend() -> str:
    value = os.getenv(_ENV_KEY, "auto")
    try:
        return _normalize_backend(value)
    except ValueError:
        warnings.warn(
            f"Invalid `{_ENV_KEY}` value `{value}`; using `auto` instead.",
            category=RuntimeWarning,
        )
        return "auto"


_DEFAULT_BACKEND: KernelBackend = _env_backend()


def has_flash() -> bool:
    return Flash is not None


def resolve_backend(
    backend: KernelBackend | str | None = None,
    *,
    allow_fallback: bool = True,
) -> Literal["flash", "torch"]:
    requested = _DEFAULT_BACKEND if backend is None else _normalize_backend(backend)

    if requested == "auto":
        return "flash" if has_flash() else "torch"

    if requested == "flash" and not has_flash():
        if allow_fallback:
            warnings.warn(f"{_FALLBACK_MESSAGE} Falling back to `torch`.", category=RuntimeWarning)
            return "torch"
        detail = f" Original import error: {_FLASH_IMPORT_ERROR!r}" if _FLASH_IMPORT_ERROR else ""
        raise RuntimeError(f"{_FALLBACK_MESSAGE}{detail}")

    return requested


def get_kernel(
    backend: KernelBackend | str | None = None,
    *,
    allow_fallback: bool = True,
):
    resolved = resolve_backend(backend, allow_fallback=allow_fallback)
    return Flash if resolved == "flash" else Torch


def set_default_backend(backend: KernelBackend | str):
    global _DEFAULT_BACKEND
    _DEFAULT_BACKEND = _normalize_backend(backend)


def get_default_backend() -> KernelBackend:
    return _DEFAULT_BACKEND


Kernel = get_kernel()

__all__ = [
    "Kernel",
    "KernelBackend",
    "get_kernel",
    "get_default_backend",
    "set_default_backend",
    "resolve_backend",
    "has_flash",
]
