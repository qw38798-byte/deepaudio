import torch

from deepaudio.loss.protocol import GANLoss

from .standard import LightningModuleAdapter
from ..utils.config import OptimizerType, OptimizerConfig


class GANAdapter(LightningModuleAdapter):
    _gan: GANLoss # GAN loss module containing discriminator network
    _gan_compiled: bool = False
    _optimizer_config_D: OptimizerConfig
    def __init__(
        self,
        *args,
        optimizer_config_D: OptimizerConfig = None,
        **kwargs
    ):
        super().__init__(
            *args, **kwargs
        )
        self._optimizer_config_D = optimizer_config_D
        self.automatic_optimization = False

    @property
    def optimizer_config(self):
        # Change default optimizer config
        if self._optimizer_config is None:
            self._optimizer_config = OptimizerConfig(
                name=OptimizerType.ADAM,
                optimizer_kwargs={"betas": (0.5, 0.9)},
            )
        return self._optimizer_config

    @property
    def optimizer_config_D(self):
        if self._optimizer_config_D is None:
            self._optimizer_config_D = OptimizerConfig(
                name=OptimizerType.ADAM,
                optimizer_kwargs={"lr": 1e-5, "betas": (0.5, 0.9)},
            )
        return self._optimizer_config_D

    @property
    def gan(self):
        """
        Get the GAN loss module.

        Returns:
            GANLoss: The configured GAN loss module
        """
        return self._gan

    def set_gan(self, gan: GANLoss):
        """
        Set the GAN loss module for adversarial training.

        Args:
            gan (GANLoss): GAN loss module containing discriminator network
        """
        self._gan = gan

    def _configure_gan(self):
        if self.enable_compile and not self._gan_compiled:
            self._gan = torch.compile(self._gan)
            self._gan_compiled = True

    def configure_model(self):
        self._configure_gan()
        return super().configure_model()

    def configure_optimizers(self):
        opt_g = self.optimizer_config.create(self.parameters())
        opt_g = self.build_optimizer_config(
            opt_g,
            self.scheduler_config.create(opt_g),
            name=f'G/{self.optimizer_config.name}',
        )

        opt_d = self.optimizer_config_D.create(self.gan.parameters())
        opt_d = self.build_optimizer_config(
            opt_d,
            self.scheduler_config.create(opt_d),
            name=f'D/{self.optimizer_config_D.name}',
        )
        return opt_g, opt_d
# EOF