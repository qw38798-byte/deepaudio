import os
from typing import Protocol

import torch
from lightning import pytorch as pl
from omegaconf import OmegaConf, DictConfig


class DeepAudioConfig(Protocol):
    experiment: ...
    environment: ...
    model: ...
    pl_module: ...
    optimizer_cfg: ...
    scheduler_cfg: ...
    data: ...
    logger: ...
    trainer: ...


def setup_environment(cfg: DictConfig | DeepAudioConfig):
    if cfg.environment.get("cuda_visible_devices"):
        os.environ["CUDA_VISIBLE_DEVICES"] = cfg.environment.cuda_visible_devices
    if cfg.environment.get("torch_matmul_precision"):
        torch.set_float32_matmul_precision(cfg.environment.torch_matmul_precision)
    if cfg.experiment.get("seed"):
        pl.seed_everything(cfg.experiment.seed)


def instantiate_model(cfg: DictConfig | DeepAudioConfig):
    if "model" in cfg and cfg.model is not None:
        return _instantiate_from_config(cfg.model)


def _instantiate_from_config(cfg: DictConfig | DeepAudioConfig, **extra_kwargs):
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)

    cfg = {**cfg, **extra_kwargs}

    if "_target"
    target = cfg.pop("_target_")
    callable_obj = _get_callable_from_string(target)
    return callable_obj(**cfg)


def _get_callable_from_string(target_str: str):
    parts = target_str.split('.')
    module = __import__(parts[0])
    obj = module
    for part in parts[1:]:
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Target '{target_str}' is not callable.")
    return obj

