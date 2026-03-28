import warnings

from typing import Any, Literal, Dict, Callable

import torch
from torch import Tensor

from deepaudio.utils.detector import SilentDetector


class RandomSampleMixin:
    _max_retries: int = 10
    _silent_detector = SilentDetector()
    _fallback_min_db: float = -30.0
    _fallback_max_gain_db: float = 12.0
    _stats: Dict[Literal[
        "total_calls",
        "silent_segments",
        "fallbacks"
    ], int] = {
        "total_calls": 0,
        "silent_segments": 0,
        "fallbacks": 0
    }

    def safe_random_sample(
        self,
        fn: Callable[[Any], Tensor],
        *args, **kwargs
    ):
        self._stats["total_calls"] += 1

        best_waveform = None
        best_metrics = None

        for _ in range(self._max_retries):
            waveform = fn(*args, **kwargs)
            is_silent, metrics = self._silent_detector(waveform)

            if best_waveform is None or (
                metrics["db"] > best_metrics["db"]
                and metrics["peak"] > best_metrics["peak"]
            ):
                best_waveform = waveform
                best_metrics = metrics

            if is_silent:
                self._stats["silent_segments"] += 1
            else:
                return waveform

        self._stats["fallbacks"] += 1
        if best_waveform is not None and best_metrics is not None:
            if best_metrics["db"] < self._fallback_min_db:
                best_waveform = _boost_to_min_dbfs(
                    best_waveform,
                    target_db=self._fallback_min_db,
                    max_gain_db=self._fallback_max_gain_db,
                )
        warnings.warn(
            f"{_get_signature(fn)}(args={args}, kwargs={kwargs}) has been called {self._max_retries} times, "
            f"return the best waveform with metrics={best_metrics}, "
            f"stats: {self._stats}"
        )
        return best_waveform


def _boost_to_min_dbfs(
    waveform: Tensor,
    target_db: float = -30.0,
    max_gain_db: float = 12.0,
) -> Tensor:
    rms = waveform.pow(2).mean(dim=-1, keepdim=True).sqrt()
    db = 20 * torch.log10(rms + 1e-8)
    gain_db = (target_db - db).clamp(max=max_gain_db)
    gain = 10 ** (gain_db / 20.0)
    out = waveform * gain
    peak = out.abs().max()
    if peak > 1:
        out = out / peak
    return out


def _get_signature(method):
    method_name = method.__name__
    if hasattr(method, '__self__'):
        class_name = method.__self__.__class__.__name__
        return f"{class_name}.{method_name}"
    else:
        return f"{method_name}"