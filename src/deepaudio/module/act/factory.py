import inspect

from torch import nn, Tensor
from .snake import Snake1d
from .types import ActType
from typing import Callable, Set


def _act_cls(act_type: ActType):
    match act_type:
        case ActType.LEAKY_RELU:
            return nn.LeakyReLU
        case ActType.GELU:
            return nn.GELU
        case ActType.GLU:
            return nn.GLU
        case ActType.TANH:
            return nn.Tanh
        case ActType.PRELU:
            return nn.PReLU
        case ActType.RELU:
            return nn.ReLU
        case ActType.SIGMOID:
            return nn.Sigmoid
        case ActType.SILU | ActType.SWISH:
            return nn.SiLU
        case ActType.SNAKE:
            return Snake1d
        case None:
            return nn.Identity
        case _:
            raise NotImplementedError(f"unsupported activation: {act_type}")


class _PrebuiltActivationCache:
    PREBUILT_PARAMS = {
        nn.ReLU: {'inplace'},
        nn.LeakyReLU: {'negative_slope', 'inplace'},
        nn.GELU: {'approximate'},
        nn.GLU: {'dim'},
        nn.Tanh: set(),
        nn.PReLU: {'num_parameters', 'init'},
        nn.Sigmoid: set(),
        nn.SiLU: {'inplace'},
        nn.Identity: set(),
        # custom
        Snake1d: {'channels', 'alpha'},
    }

    def __init__(self):
        self.dynamic_cache = {}

    def _get_params(self, func: Callable) -> Set[str]:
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


def _prepare_kwargs(act_type: ActType, kwargs: dict) -> dict:
    processed = kwargs.copy()

    match act_type:
        case ActType.SNAKE:
            if 'channels' not in processed:
                raise ValueError("Snake activation requires 'channels' parameter")

        case ActType.GLU:
            if 'dim' not in processed:
                processed['dim'] = -1

        case ActType.PRELU:
            if 'num_parameters' not in processed:
                processed['num_parameters'] = 1
    return processed


class ACTFactory:
    _signature = _PrebuiltActivationCache()

    @staticmethod
    def create(act_type: ActType, *args, **kwargs):
        if act_type is None:
            return nn.Identity()

        act_cls = _act_cls(act_type)
        processed_kwargs = _prepare_kwargs(act_type, kwargs)
        filtered_kwargs = ACTFactory._signature.filter_kwargs(act_cls, processed_kwargs)

        return act_cls(*args, **filtered_kwargs)


def create(act_type: ActType, *args, **kwargs):
    return ACTFactory.create(act_type, *args, **kwargs)


class Act(nn.Module):
    def __init__(self, act_type: ActType, *args, **kwargs):
        super().__init__()
        self.act_type = act_type
        self.act_fn = ACTFactory.create(act_type, *args, **kwargs)

    @staticmethod
    def channels_before(act_type: ActType, channels: int):
        """
        Get the number of channels before activation

        Args:
            channels (int): after activation

        Returns:
            _type_: before activation
        """
        match act_type:
            case ActType.GLU:
                return channels * 2
            case _:
                return channels

    @staticmethod
    def channels_after(act_type: ActType, channels: int):
        match act_type:
            case ActType.GLU:
                return channels // 2
            case _:
                return channels

    def forward(self, x: Tensor) -> Tensor:
        return self.act_fn(x)
# EOF