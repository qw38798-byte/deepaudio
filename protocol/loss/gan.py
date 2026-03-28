from typing import Dict, Tuple, Protocol, Any

from torch import Tensor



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


class GANLoss(Protocol):
    def discriminator_loss(self, fake: Tensor, real: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        ...

    def generator_loss(self, fake: Tensor, real: Tensor) -> Tuple[Tensor, Dict[str, Tensor]]:
        ...

    # From nn.Module
    training: bool
    _modules: dict

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    def forward(self, *args: Any, **kwargs: Any) -> Any: ...
    def to(self, device: Any) -> 'GANLoss': ...
    def train(self, mode: bool = True) -> 'GANLoss': ...
    def eval(self) -> 'GANLoss': ...
    def parameters(self) -> Any: ...