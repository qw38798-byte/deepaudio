import torch

from deepaudio.protocol.loss import GANLoss

from .adapter import LightningModuleAdapter


class GANAdapter(LightningModuleAdapter):
    _gan_loss: GANLoss # GAN loss module containing discriminator network
    _compiled_D: bool = False
    def __init__(
        self,
        lr_D_scale: float = 0.1,
        **adapter_kwargs
    ):
        super().__init__(
            **adapter_kwargs
        )
        self.lr_D_scale = lr_D_scale
        # optimizer_kwargs={"betas": (0.5, 0.9)},
        self.automatic_optimization = False

    @property
    def gan_loss(self):
        """
        Get the GAN loss module.

        Returns:
            GANLoss: The configured GAN loss module
        """
        return self._gan_loss

    def set_gan_loss(self, gan_loss: GANLoss):
        """
        Set the GAN loss module for adversarial training.

        Args:
            gan (GANLoss): GAN loss module containing discriminator network
        """
        self._gan_loss = gan_loss

    def _configure_gan_loss(self):
        if self.enable_compile and not self._compiled_D:
            self._gan_loss = torch.compile(self._gan_loss)
            self._compiled_D = True

    def configure_model(self):
        self._configure_gan_loss()
        return super().configure_model()

    def configure_optimizers(self):
        optimizer_g = self.create_optimizer(self.model.parameters())
        optimizer_g_config = self.build_optimizer_config(
            optimizer_g,
            self.create_scheduler(optimizer_g),
            name='G',
        )

        optimizer_d = self.create_optimizer(
            self.gan_loss.parameters(),
            lr=self.lr_D_scale * optimizer_g.param_groups[0]['lr']
        )
        optimizer_d_config = self.build_optimizer_config(
            optimizer_d,
            self.create_scheduler(optimizer_d),
            name='D',
        )
        return optimizer_g_config, optimizer_d_config
# EOF
