import inspect
from torch import nn, Tensor, Size
from typing import Callable, Set, Union
from .types import NORM


def _norm_cls(norm_type: NORM):
    """
    Returns a normalization layer based on the specified type.
    """
    match norm_type:
        case NORM.BATCH_1D:
            return nn.BatchNorm1d

        case NORM.GROUP | NORM.GROUP_32:
            return nn.GroupNorm

        case NORM.LAYER:
            return nn.LayerNorm

        case NORM.RMS:
            return nn.RMSNorm

        case NORM.INSTANCE_2D:
            return nn.InstanceNorm2d

        case None | "none" | "None":
            return nn.Identity

        case _:
            raise NotImplementedError(f"normalization {norm_type} not implemented")


class _PrebuiltSignatureCache:
    PREBUILT_PARAMS = {
        nn.BatchNorm1d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.BatchNorm2d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.BatchNorm3d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.GroupNorm: {'num_groups', 'num_channels', 'eps', 'affine'},
        nn.LayerNorm: {'normalized_shape', 'eps', 'elementwise_affine'},
        nn.InstanceNorm1d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.InstanceNorm2d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.InstanceNorm3d: {'num_features', 'eps', 'momentum', 'affine', 'track_running_stats'},
        nn.LocalResponseNorm: {'size', 'alpha', 'beta', 'k'},
        nn.RMSNorm: {'normalized_shape', 'eps', 'elementwise_affine'},
    }

    def __init__(self):
        self.dynamic_cache = {}

    def _get_params(self, func: Callable[[Tensor], Tensor]) -> Set[str]:
        if func in self.PREBUILT_PARAMS:
            return self.PREBUILT_PARAMS[func]

        if func in self.dynamic_cache:
            return self.dynamic_cache[func]

        try:
            sig = inspect.signature(func)
            params = set(sig.parameters.keys())
        except (ValueError, TypeError):
            params = set()

        self.dynamic_cache[func] = params
        return params

    def filter_kwargs(self, func: Callable, kwargs: dict) -> dict:
        valid_params = self._get_params(func)
        return {k: v for k, v in kwargs.items() if k in valid_params}


NORM_SHAPE = Union[int, Size]

class NormFactory:
    _signature = _PrebuiltSignatureCache()

    @staticmethod
    def create(norm_type: NORM, nomalized_shape: NORM_SHAPE, **kwargs):
        norm_cls = _norm_cls(norm_type)
        kwargs = NormFactory._signature.filter_kwargs(norm_cls, kwargs)

        if norm_cls is nn.GroupNorm:
            num_channels = nomalized_shape
            if "num_groups" not in kwargs.keys():
                if num_channels % 16 == 0:
                    num_groups = num_channels // 16
                else:
                    num_groups = 1
                kwargs["num_groups"] = num_groups

            return norm_cls(num_channels=num_channels, **kwargs)

        return norm_cls(nomalized_shape, **kwargs)


def create(norm_type: NORM, *args, **kwargs):
    return NormFactory.create(norm_type, *args, **kwargs)


class Norm(nn.Module):
    def __init__(self, norm_type: NORM, *args, **kwargs):
        super().__init__()
        self.norm_fn = NormFactory.create(norm_type, *args, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm_fn(x)
# EOF