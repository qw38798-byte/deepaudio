from typing import Protocol

from torch import Tensor


class LLM(Protocol):
    def encode(self, text: str | list[str]) -> Tensor:
        ...

    @staticmethod
    def _move_obj_to(obj, device: str):
        if isinstance(obj, Tensor):
            return obj.to(device)
        if isinstance(obj, dict):
            return {k: LLM._move_obj_to(v, device) for k, v in obj.items()}
        if isinstance(obj, list):
            return [LLM._move_obj_to(v, device) for v in obj]
        if isinstance(obj, tuple):
            return tuple(LLM._move_obj_to(v, device) for v in obj)
        return obj