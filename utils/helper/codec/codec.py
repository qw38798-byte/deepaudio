from enum import StrEnum, auto
from functools import lru_cache
from typing import Any

from torch import nn, Tensor
from einops import rearrange

from deepaudio.protocol.model import Codec


class CodecType(StrEnum):
    DYNA = auto()
    DAC = auto()


class VqType(StrEnum):
    RVQ = auto()
    FSQ = auto()


_SKIP_PROTOCOL_NAMES = {
    "model",
    "training",
    "_modules",
    "Config",
    "default_checkpoint_path",
    "config",
}


@lru_cache(maxsize=1)
def _codec_protocol_members() -> tuple[set[str], set[str]]:
    method_names: set[str] = set()
    attr_names: set[str] = set()

    for cls in Codec.__mro__:
        if cls is object:
            continue
        if not cls.__module__.startswith("deepaudio."):
            continue

        for name in getattr(cls, "__annotations__", {}):
            if not name.startswith("_") and name not in _SKIP_PROTOCOL_NAMES:
                attr_names.add(name)

        for name, value in cls.__dict__.items():
            if name.startswith("_") or name in _SKIP_PROTOCOL_NAMES:
                continue
            if callable(value):
                method_names.add(name)
            elif isinstance(value, property):
                attr_names.add(name)

    return method_names, attr_names


def _make_method_delegate(name: str):
    def _delegate(self, *args: Any, **kwargs: Any):
        return getattr(self.model, name)(*args, **kwargs)
    _delegate.__name__ = name
    return _delegate


def _make_attr_delegate(name: str):
    return property(lambda self, _name=name: getattr(self.model, _name))


def _bind_codec_protocol(cls):
    method_names, attr_names = _codec_protocol_members()

    for name in method_names:
        if name not in cls.__dict__:
            setattr(cls, name, _make_method_delegate(name))

    for name in attr_names:
        if name not in cls.__dict__:
            setattr(cls, name, _make_attr_delegate(name))

    return cls


@_bind_codec_protocol
class CodecHelper(nn.Module, Codec):
    """Thin wrapper around a codec backend with protocol-first public API.

    Design goals:
    - Keep a stable helper entrypoint (`CodecHelper`) for callers.
    - Explicitly expose `Codec` protocol methods for discoverability/type hints.
    - Transparently delegate all other attributes to the wrapped backend model.
    """
    def __init__(
        self,
        codec_type: CodecType = CodecType.DYNA,
        frozen: bool = True,
    ):
        super().__init__()

        self.codec_type = codec_type
        self.vq_type: VqType = None
        self.init_codec(codec_type)

        if frozen:
            for param in self.model.parameters():
                param.requires_grad = False
        self.frozen = frozen

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def init_codec(self, codec_type: CodecType = CodecType.DYNA):
        match codec_type:
            case CodecType.DYNA:
                from deepaudio.model import load_model
                self._model = load_model("dynacodec")
                self.vq_type = VqType.FSQ

            case CodecType.DAC:
                from deepaudio.zoo.dac import DAC
                self._model = DAC()
                self.vq_type = VqType.RVQ
            case _:
                raise NotImplementedError(f"{codec_type} not implemented")

    @property
    def model(self):
        return self._model

    def __getattr__(self, name: str):
        # Keep nn.Module behavior first, then proxy unknown attrs to backend model.
        try:
            return super().__getattr__(name)
        except AttributeError:
            model = self.__dict__.get("_model", None)
            if model is not None and hasattr(model, name):
                return getattr(model, name)
            raise

    def __dir__(self):
        base = set(super().__dir__())
        model = self.__dict__.get("_model", None)
        if model is not None:
            base.update(dir(model))
        return sorted(base)

    def parse_codes_or_latents(self, codes_or_latents: Tensor) -> Tensor:
        # batch_size, time_steps, num_codebooks, codebook_dim
        match self.vq_type:
            case VqType.FSQ:
                return rearrange(codes_or_latents, "b t c d -> b t (c d)")
            case VqType.RVQ:
                # The residual addition of RVQ is after out_proj,
                # therefore sum over codebooks is inappropriate.
                # return codes.sum(dim=-2)
                return rearrange(codes_or_latents, "b t c d -> b t (c d)")
            case _:
                raise NotImplementedError