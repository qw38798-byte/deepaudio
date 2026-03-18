import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

import torch
import lightning.pytorch as pl

from deepaudio.data_module.abc import BaseDataModule
from deepaudio.pl_module.abc import BaseLightningModule


def configure_environment(cfg):
    if "torch_matmul_precision" in cfg:
        torch.set_float32_matmul_precision(cfg.torch_matmul_precision)
    else:
        torch.set_float32_matmul_precision("medium")

    if "seed" in cfg:
        pl.seed_everything(cfg.seed)


@hydra.main(version_base="1.3", config_path="configs", config_name="main")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    # cfg = OmegaConf.to_container(cfg, resolve=True)
    configure_environment(cfg=cfg.environment)
    optimizer_config = instantiate(cfg.optimizer)
    if "pl_module" in cfg:
        pl_module: BaseLightningModule = instantiate(
            cfg.pl_module,
            model_or_dict=cfg.model_or_dict,
            optimizer_config=optimizer_config,
        )
    else:
        pl_module: BaseLightningModule = instantiate(
            cfg.task,
            model_or_dict=cfg.model_or_dict,
            optimizer_config=optimizer_config,
        )

    data_module: BaseDataModule = instantiate(cfg.data_module)
    dataloader_config = cfg.data_module.get("dataloader_config", None)
    train_dataloader_config = cfg.data_module.get("train_dataloader_config", None)
    if dataloader_config:
        dataloader_config = instantiate(dataloader_config)
        data_module.update_dataloader_config(**dataloader_config)
    if train_dataloader_config:
        train_dataloader_config = instantiate(train_dataloader_config)
        data_module.update_train_dataloader_config(**train_dataloader_config)

    try:
        import wandb
        logger = instantiate(
            cfg.logger,
            project=pl_module.subdir,
            name=pl_module.name,
        )
    except ImportError:
        logger = instantiate(
            cfg.logger,
            save_dir=pl_module.workspace,
            version=pl_module.subdir,
            sub_dir=pl_module.name,
        )

    trainer = pl.Trainer(
        logger=logger,
        **cfg.trainer
    )

    trainer.fit(pl_module, datamodule=data_module)

if __name__ == "__main__":
    main()