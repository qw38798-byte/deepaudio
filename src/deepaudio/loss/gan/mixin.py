import warnings
from typing import Callable, Optional

import torch
from torch import nn, Tensor
from einops import rearrange

from deepaudio.protocol.loss import GAN

from .types import GanType


class HingeGAN:
    @staticmethod
    def fake_loss(fake_logits: Tensor):
        return nn.functional.relu(1 + fake_logits).mean()

    @staticmethod
    def real_loss(real_logits: Tensor):
        return nn.functional.relu(1 - real_logits).mean()

    @staticmethod
    def adv_loss(fake_logits: Tensor):
        return - fake_logits.mean()


class LSGAN:
    @staticmethod
    def fake_loss(fake_logits: Tensor):
        return (fake_logits ** 2).mean()

    @staticmethod
    def real_loss(real_logits: Tensor):
        return torch.mean((1 - real_logits) ** 2)

    @staticmethod
    def adv_loss(fake_logits: Tensor):
        return torch.mean((1 - fake_logits) ** 2)


class WGAN:
    @staticmethod
    def fake_loss(fake_logits: Tensor):
        return fake_logits.mean()

    @staticmethod
    def real_loss(real_logits: Tensor):
        return -real_logits.mean()

    @staticmethod
    def adv_loss(fake_logits: Tensor):
        return -fake_logits.mean()


class GANMixin:
    _gan_cls: GAN = HingeGAN
    _feature_loss: Callable[[Tensor, Tensor], Tensor] = staticmethod(nn.functional.l1_loss)
    _gradient_penalty: Optional[float] = None

    def set_gan(self, name: GanType, gradient_penalty: Optional[float] = None):
        match name:
            case GanType.Hinge:
                cls = HingeGAN
            case GanType.LSGAN:
                cls = LSGAN
            case GanType.WGAN:
                cls = WGAN
            case _:
                raise ValueError(f"Unknown GAN type: {cls}")

        self._gan_cls = cls
        self._gradient_penalty = gradient_penalty

    @property
    def gan_cls(self):
        return self._gan_cls

    @property
    def gradient_penalty(self):
        return self._gradient_penalty

    def set_feature_loss(self, loss_fn: Callable[[Tensor, Tensor], Tensor]):
        self._feature_loss = loss_fn

    @property
    def loss_fn(self):
        return self._feature_loss

    def fake_loss(self, fake_logits):
        loss = self.gan_cls.fake_loss(fake_logits)
        return loss

    def real_loss(self, real_logits):
        loss = self.gan_cls.real_loss(real_logits)
        return loss

    def adv_loss(self, fake_logits):
        loss = self.gan_cls.adv_loss(fake_logits)
        return loss

    def feature_loss(self, fake_features: Tensor, real_features: Tensor):
        """
        Compute feature matching loss.

        Note: Make sure the `real_features` is detached.

        Args:
            fake_features (Tensor): _description_

            real_features (Tensor): _description_
        """
        if real_features.requires_grad:
            warnings.warn(
                f"`real_features` still requires grad when computing `feature_loss`"
            )
        loss = self.loss_fn(fake_features, real_features)

        return loss

    def compute_gradient_penalty(
        self,
        fake: Tensor,
        real: Tensor,
    ):
        ''' Compute the gradient penalty where from the wgan-gp.

        Pose L1-Lipschitz constraint on D.

        Args:
            D ([Moudle]): Discriminator
            fake ([tensor]): fake data from G
            real ([tensor]): real data from the dataset

        Returns:
            [tensor]: computed the gradient penalty
        '''
        if self.gradient_penalty is None:
            return 0

        # compute gradient penalty
        alpha = torch.rand_like(real)

        interpolated: Tensor = alpha * real + (1 - alpha) * fake
        interpolated.requires_grad_(True)
        # (*,)
        out = self(interpolated)

        # get gradient w,r,t. interpolates
        grad = torch.autograd.grad(
            outputs=out,
            inputs = interpolated,
            grad_outputs = torch.ones_like(out),
            retain_graph = True,
            create_graph = True,
            only_inputs = True
        )[0]

        grad_norm = torch.sqrt(torch.sum(grad ** 2, dim=tuple(range(1, grad.ndim))) + 1e-12)
        gradient_penalty = torch.mean((grad_norm - 1) ** 2)
        return gradient_penalty

    @staticmethod
    def random_weight(x: Tensor):
        x = rearrange(x, "b ... -> b (...)")
        weight = torch.randn_like(x)
        return (x * weight).sum(dim=-1)
# EOF
