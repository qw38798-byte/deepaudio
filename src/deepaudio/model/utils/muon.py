from dataclasses import dataclass
from typing import Callable, Sequence

from torch import Tensor, nn


def default_muon_name_filter(name: str) -> bool:
    return "weight" in name


def default_muon_param_filter(param: Tensor) -> bool:
    return param.ndim == 2


@dataclass(eq=False)
class MuonParameterSplit:
    muon: list[Tensor]
    other: list[Tensor]

    def as_tuple(self) -> tuple[list[Tensor], list[Tensor]]:
        return self.muon, self.other


def split_muon_and_other_parameters(
    module: nn.Module,
    *,
    name_filter: Callable[[str], bool] = default_muon_name_filter,
    param_filter: Callable[[Tensor], bool] = default_muon_param_filter,
    include_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
    require_grad_only: bool = True,
    recurse: bool = True,
    deduplicate: bool = True,
) -> MuonParameterSplit:
    """
    Split module parameters into Muon and non-Muon sets.

    Muon params satisfy both `name_filter` and `param_filter`.
    """

    if include_names is not None:
        include_names = tuple(include_names)
    if exclude_names is not None:
        exclude_names = tuple(exclude_names)

    muon_params: list[Tensor] = []
    other_params: list[Tensor] = []
    seen: set[int] = set()

    for name, param in module.named_parameters(recurse=recurse):
        if require_grad_only and not param.requires_grad:
            continue

        if deduplicate:
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)

        valid_name = name_filter(name)
        if include_names is not None:
            valid_name = valid_name and any(token in name for token in include_names)
        if exclude_names is not None:
            valid_name = valid_name and not any(token in name for token in exclude_names)

        if valid_name and param_filter(param):
            muon_params.append(param)
        else:
            other_params.append(param)

    return MuonParameterSplit(muon=muon_params, other=other_params)


def muon_and_other_parameters(
    module: nn.Module,
    *,
    name_filter: Callable[[str], bool] = default_muon_name_filter,
    param_filter: Callable[[Tensor], bool] = default_muon_param_filter,
    include_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
    require_grad_only: bool = True,
    recurse: bool = True,
    deduplicate: bool = True,
) -> tuple[list[Tensor], list[Tensor]]:
    split = split_muon_and_other_parameters(
        module,
        name_filter=name_filter,
        param_filter=param_filter,
        include_names=include_names,
        exclude_names=exclude_names,
        require_grad_only=require_grad_only,
        recurse=recurse,
        deduplicate=deduplicate,
    )
    return split.as_tuple()


class MuonParameterPartitioner:
    """
    Cache-aware helper that computes and stores Muon/non-Muon splits for a module.
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        name_filter: Callable[[str], bool] = default_muon_name_filter,
        param_filter: Callable[[Tensor], bool] = default_muon_param_filter,
        include_names: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        require_grad_only: bool = True,
        recurse: bool = True,
        deduplicate: bool = True,
    ):
        self.module = module
        self.name_filter = name_filter
        self.param_filter = param_filter
        self.include_names = include_names
        self.exclude_names = exclude_names
        self.require_grad_only = require_grad_only
        self.recurse = recurse
        self.deduplicate = deduplicate
        self._cache: MuonParameterSplit | None = None

    def refresh(self) -> None:
        self._cache = None

    def split(self, *, refresh: bool = False) -> MuonParameterSplit:
        if refresh or self._cache is None:
            self._cache = split_muon_and_other_parameters(
                self.module,
                name_filter=self.name_filter,
                param_filter=self.param_filter,
                include_names=self.include_names,
                exclude_names=self.exclude_names,
                require_grad_only=self.require_grad_only,
                recurse=self.recurse,
                deduplicate=self.deduplicate,
            )
        return self._cache

    @property
    def muon_parameters(self) -> list[Tensor]:
        return self.split().muon

    @property
    def other_parameters(self) -> list[Tensor]:
        return self.split().other

    @property
    def muon_and_other_parameters(self) -> tuple[list[Tensor], list[Tensor]]:
        return self.split().as_tuple()


class MuonMixin:
    """
    Backward-compatible mixin interface.

    This mixin does not inherit from `nn.Module`. It expects `self` to be an
    `nn.Module` at runtime and delegates splitting to function-based utilities.
    """

    _muon_split_cache: MuonParameterSplit | None = None

    def _is_valid_muon_parameter(self, param: Tensor) -> bool:
        return default_muon_param_filter(param)

    def _is_valid_muon_name(self, name: str) -> bool:
        return default_muon_name_filter(name)

    def refresh_muon_parameter_cache(self) -> None:
        self._muon_split_cache = None

    @property
    def muon_and_other_parameters(self) -> tuple[list[Tensor], list[Tensor]]:
        if not isinstance(self, nn.Module):
            raise TypeError("`MuonMixin` must be mixed into an nn.Module-compatible object.")

        if self._muon_split_cache is None:
            self._muon_split_cache = split_muon_and_other_parameters(
                self,
                name_filter=self._is_valid_muon_name,
                param_filter=self._is_valid_muon_parameter,
            )
        return self._muon_split_cache.as_tuple()


__all__ = [
    "MuonMixin",
    "muon_and_other_parameters",
]
