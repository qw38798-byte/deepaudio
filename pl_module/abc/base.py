import warnings
import pickle
from typing import List, Literal, Dict, Iterable

from torch import Tensor
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from lightning import pytorch as pl
from omegaconf import DictConfig, OmegaConf

from deepaudio.environ import DEFAULT_WORKSPACE

from ..utils import (
    CallbackConfig,
    OptimizerType, OptimizerConfig,
    SchedulerType, SchedulerConfig,
)


class BaseLightningModule(pl.LightningModule):
    _optimizer_config: OptimizerConfig
    _scheduler_config: SchedulerConfig
    def __init__(
        self,
        workspace: str = None,
        subdir: str = None,
        name: str = None,
        debug_monitors: List[Literal["unused", "inf", "nan"]] = None,
        optimizer_config: OptimizerConfig = None,
        scheduler_config: SchedulerConfig = None,
        tiny_overfit: bool = False,
    ):
        super().__init__()

        optimizer_config = self._convert_dict_config(optimizer_config)
        scheduler_config = self._convert_dict_config(scheduler_config)
        self.save_hyperparameters(
            'optimizer_config', 'scheduler_config', 'tiny_overfit'
        )

        if workspace is None:
            workspace = DEFAULT_WORKSPACE
        if subdir is None:
            subdir = self.__class__.__name__
        if name is None:
            name = "base_default_name"

        self.workspace = workspace
        self.subdir = subdir

        self.name = name
        self.debug_monitors = debug_monitors
        self.callback_config = CallbackConfig(
            workspace=workspace,
            subdir=self.subdir,
            name=name,
            debug_monitors=debug_monitors,
        )

        self._optimizer_config = optimizer_config
        self._scheduler_config = scheduler_config
        self.tiny_overfit = tiny_overfit
        self._tiny_overfit_batch = None

    @property
    def optimizer_config(self):
        if self._optimizer_config is None:
            self._optimizer_config = OptimizerConfig(name=OptimizerType.ADAM)
        return self._optimizer_config

    @property
    def scheduler_config(self):
        if self._scheduler_config is None:
            self._scheduler_config = SchedulerConfig(name=SchedulerType.COSINE)
        return self._scheduler_config

    def configure_optimizers(self):
        if self.optimizer_config.name == OptimizerType.MUON:
            muon_parameters, adamw_parameters = self.muon_and_other_parameters
            optimizer = self.optimizer_config.create(
                _require_grad_only(muon_parameters),
                adamw_parameters=_require_grad_only(adamw_parameters),
            )
        else:
            optimizer = self.optimizer_config.create(_require_grad_only(self.parameters()))
        scheduler = self.scheduler_config.create(optimizer)
        return self.build_optimizer_config(optimizer, scheduler)

    @property
    def muon_and_other_parameters(self):
        raise NotImplementedError

    def build_optimizer_config(
        self,
        optimizer,
        scheduler = None,
        name: str = None,
    ):
        config_dict = {"optimizer": optimizer}

        if scheduler is not None:
            config_dict["lr_scheduler"] = {
                "scheduler": scheduler,
                "interval": self.scheduler_config.interval,
                "frequency": self.scheduler_config.frequency,
                "name": name
            }
        return config_dict

    def configure_callbacks(self):
        return self.callback_config.create()

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        batch = super().on_after_batch_transfer(batch, dataloader_idx)

        if not self.tiny_overfit or not self.training:
            return batch

        if self._tiny_overfit_batch is None:
            self._tiny_overfit_batch = _clone_batch(batch)
            warnings.warn("`tiny_overfit=True`: reusing the first training batch for all train steps.")

        return self._tiny_overfit_batch

    def log_figure(self, name: str, fig: Figure, close: bool = True):
        """
        Log matplotlib figure to supported loggers (TensorBoard, WandB, etc.).

        Args:
            name (str): Name identifier for the image
            fig (matplotlib.figure.Figure): Figure object to log
            close (bool): Whether to close the figure after logging (prevents memory leaks)
        """
        if isinstance(self.logger, TensorBoardLogger):
            self.logger.experiment.add_figure(
                name, fig, self.global_step
            )
        elif isinstance(self.logger, WandbLogger):
            try:
                import wandb
                self.logger.experiment.log({name: wandb.Image(fig)}, step=self.global_step)
            except Exception as e:
                warnings.warn(f"wandb.Image logging failed, fallback to raw figure: {e}")
                self.logger.experiment.log({name: fig}, step=self.global_step)
        else:
            warnings.warn(f"Logger not supported: {self.logger}")
            close = False

        if close:
            plt.close(fig)


    def log_figures(self, name: str, fig_list: List[Figure], close: bool = True):
        for i, fig in enumerate(fig_list):
            self.log_figure(f"{name}/{i}", fig, close)

    def log_dict(
        self,
        dictionary: Dict[str, Tensor],
        *args,
        prefix: str= None,
        enable_graph: bool = False,
        **kwargs
    ):
        """
        Log a dictionary of metrics with optional prefix.

        Args:
            dictionary: Dictionary of metric names and values
            prefix: Optional prefix to add to all metric names
            *args: Additional arguments for parent log_dict
            **kwargs: Additional keyword arguments for parent log_dict

        Returns:
            Result from parent log_dict call
        """

        if prefix is not None:
            dictionary = {
                f"{prefix}/{key}": (
                    value if enable_graph else value.detach() if hasattr(value, "detach") else value
                )
                for key, value in dictionary.items()
            }
        return super().log_dict(
            dictionary,
            *args,
            enable_graph=enable_graph,
            **kwargs
        )

    @staticmethod
    def _convert_dict_config(config: DictConfig):
        if isinstance(config, DictConfig):
            config = OmegaConf.to_object(config)
        if not _is_serializable(config):
            raise TypeError(f"Config is not serializable: {type(config).__name__}")
        return config


def _is_serializable(obj) -> bool:
    try:
        pickle.dumps(obj)
        return True

    except Exception as e:
        warnings.warn(f"Object is not serializable: {e}")
        return False


def _require_grad_only(params: Iterable[Tensor]):
    return [p for p in params if p.requires_grad]


def _clone_batch(batch):
    if isinstance(batch, Tensor):
        return batch.clone()
    if isinstance(batch, dict):
        return {k: _clone_batch(v) for k, v in batch.items()}
    if isinstance(batch, list):
        return [_clone_batch(v) for v in batch]
    if isinstance(batch, tuple):
        return tuple(_clone_batch(v) for v in batch)
    return batch
# EOF
