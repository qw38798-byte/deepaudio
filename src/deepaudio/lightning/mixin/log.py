import warnings

from torch import Tensor
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from matplotlib import pyplot as plt
from matplotlib.figure import Figure


class LogMixin:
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

    def log_figures(self, name: str, fig_list: list[Figure], close: bool = True):
        for i, fig in enumerate(fig_list):
            self.log_figure(f"{name}/{i}", fig, close)

    def log_dict(
        self,
        dictionary: dict[str, Tensor],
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