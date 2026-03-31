from typing import Dict, Tuple, Protocol

from torch import Tensor

from ..module import Module



class GAN(Protocol):
    """Interface for GAN loss computation strategies."""

    def real_loss(self, real_logits: Tensor) -> Tensor:
        """Compute discriminator loss for real samples.

        Args:
            real_logits: Discriminator output logits for real samples.

        Returns:
            Loss tensor for real samples.
        """
        ...

    def fake_loss(self, fake_logits: Tensor) -> Tensor:
        """Compute discriminator loss for fake samples.

        Args:
            fake_logits: Discriminator output logits for fake/generated samples.

        Returns:
            Loss tensor for fake samples.
        """
        ...

    def adv_loss(self, fake_logits: Tensor) -> Tensor:
        """Compute generator adversarial loss.

        Args:
            fake_logits: Discriminator output logits for fake/generated samples.

        Returns:
            Loss tensor for generator update.
        """
        ...


class GANLoss(Module):
    def discriminator_loss(self, fake: Tensor, real: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        ...

    def generator_loss(self, fake: Tensor, real: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        ...