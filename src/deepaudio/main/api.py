from __future__ import annotations

from typing import Any

import lightning.pytorch as pl
import torch
from hydra.utils import get_class, instantiate
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf

from deepaudio.data_module.abc import BaseDataModule
from deepaudio.optim.optimizer import OptimizerConfigRegistry
from deepaudio.optim.scheduler import SchedulerConfigRegistry, SequentialSchedulerConfig
from deepaudio.protocol.optim import OptimizerType, SchedulerType
from deepaudio.protocol.lightning import CallbackType


def _to_object(cfg: Any) -> Any:
    if cfg is None:
        return None
    return OmegaConf.to_object(cfg) if isinstance(cfg, DictConfig) else cfg


def _resolve_optimizer_name(name: str):
    try:
        return OptimizerType(name)
    except ValueError:
        return name


def _resolve_scheduler_name(name: str):
    try:
        return SchedulerType(name)
    except ValueError:
        return name


def configure_environment(cfg: DictConfig | None):
    if cfg is None:
        return

    torch.set_float32_matmul_precision(cfg.get("torch_matmul_precision", "medium"))

    seed = cfg.get("seed")
    if seed is not None:
        pl.seed_everything(seed)


def instantiate_optimizer_config(cfg: DictConfig):
    if "_target_" in cfg:
        return instantiate(cfg)

    optimizer_name = _resolve_optimizer_name(str(cfg.name))
    optimizer_kwargs = _to_object(cfg.get("kwargs", {})) or {}
    optimizer_config_cls = OptimizerConfigRegistry.get(optimizer_name)
    return optimizer_config_cls(**optimizer_kwargs)


def instantiate_scheduler_config(cfg: DictConfig):
    if "_target_" in cfg:
        return instantiate(cfg, _convert_="object")

    scheduler_name = str(cfg.name).lower()
    if scheduler_name == "sequential":
        scheduler_configs = tuple(
            instantiate_scheduler_config(item_cfg)
            for item_cfg in cfg["items"]
        )
        milestones = cfg.get("milestones")
        milestones = tuple(milestones) if milestones is not None else None
        return SequentialSchedulerConfig(
            scheduler_configs=scheduler_configs,
            milestones=milestones,
        )

    scheduler_name = _resolve_scheduler_name(str(cfg.name))
    scheduler_kwargs = _to_object(cfg.get("kwargs", {})) or {}
    scheduler_config_cls = SchedulerConfigRegistry.get(scheduler_name)
    return scheduler_config_cls(**scheduler_kwargs)


def instantiate_model(cfg: DictConfig):
    return instantiate(cfg)


def instantiate_lightning_module(
    cfg: DictConfig,
    model,
    optimizer_config,
    scheduler_config,
):
    target_cfg = cfg.get("task")
    if target_cfg is None:
        target_cfg = cfg.get("pl_module")
    if target_cfg is None:
        raise ValueError("Either `task` or `pl_module` must be provided.")
    target_cls = get_class(target_cfg["_target_"])
    target_kwargs = _to_object(target_cfg)
    target_kwargs.pop("_target_", None)
    target_kwargs.update(
        model_or_dict=model,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
    )
    lightning_module = target_cls(**target_kwargs)

    experiment_cfg = cfg.get("experiment", {})
    workspace = experiment_cfg.get("workspace")
    run_name = experiment_cfg.get("name")
    if workspace is not None and run_name is not None and hasattr(lightning_module, "update_callback_kwargs"):
        lightning_module.update_callback_kwargs(
            CallbackType.CHECKPOINT,
            workspace=workspace,
            subdir=run_name,
            run_name=run_name,
        )

    return lightning_module


def instantiate_data_module(cfg: DictConfig) -> BaseDataModule:
    data_module: BaseDataModule = instantiate(cfg.data_module)

    dataloader_config = cfg.data_module.get("dataloader_config")
    if dataloader_config is not None:
        data_module.update_dataloader_config(**instantiate(dataloader_config))

    train_dataloader_config = cfg.data_module.get("train_dataloader_config")
    if train_dataloader_config is not None:
        data_module.update_train_dataloader_config(**instantiate(train_dataloader_config))

    val_dataloader_config = cfg.data_module.get("val_dataloader_config")
    if val_dataloader_config is not None:
        data_module.update_val_dataloader_config(**instantiate(val_dataloader_config))

    return data_module


def instantiate_logger(cfg: DictConfig):
    logger_cfg = cfg.logger
    logger_target = logger_cfg.get("_target_", "")
    experiment_cfg = cfg.get("experiment", {})
    logger_kwargs = {}

    if logger_target.endswith("WandbLogger"):
        logger_kwargs["project"] = experiment_cfg.get("project", "deepaudio")
        logger_kwargs["name"] = experiment_cfg.get("name", "default")
        logger_kwargs["save_dir"] = experiment_cfg.get("workspace", ".")
    elif logger_target.endswith("TensorBoardLogger"):
        logger_kwargs["save_dir"] = experiment_cfg.get("workspace", ".")
        logger_kwargs["name"] = experiment_cfg.get("project", "deepaudio")
        logger_kwargs["version"] = experiment_cfg.get("name", "default")

    logger = instantiate(logger_cfg, **logger_kwargs)
    assert isinstance(logger, (TensorBoardLogger, WandbLogger))
    return logger


def instantiate_trainer(cfg: DictConfig, logger):
    return pl.Trainer(
        logger=logger,
        **_to_object(cfg.trainer),
    )


def run_train(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    configure_environment(cfg.get("environment"))
    model = instantiate_model(cfg.model)
    optimizer_config = instantiate_optimizer_config(cfg.optimizer)
    scheduler_config = instantiate_scheduler_config(cfg.scheduler)
    lightning_module = instantiate_lightning_module(
        cfg,
        model=model,
        optimizer_config=optimizer_config,
        scheduler_config=scheduler_config,
    )
    data_module = instantiate_data_module(cfg)
    logger = instantiate_logger(cfg)
    trainer = instantiate_trainer(cfg, logger)

    fit_cfg = cfg.get("fit", {})
    trainer.fit(
        lightning_module,
        datamodule=data_module,
        ckpt_path=fit_cfg.get("ckpt_path"),
    )
