import os
from typing import Iterable


def _iter_names(names: str | Iterable[str]) -> list[str]:
    if isinstance(names, str):
        return [names]
    return list(names)


def get_env_value(
    names: str | Iterable[str],
    default: str | None = None,
) -> str | None:
    for name in _iter_names(names):
        # print(name)
        value = os.getenv(name)
        # print(value)
        if value:
            return os.path.expanduser(value)
    if default is None:
        return None
    return os.path.expanduser(default)


def get_env_path(
    names: str | Iterable[str],
    default: str | None = None,
) -> str:
    value = get_env_value(names, default)
    if value is None:
        tried = ", ".join(_iter_names(names))
        raise RuntimeError(
            f"Environment path is not configured. Set one of: {tried}."
        )
    return value
